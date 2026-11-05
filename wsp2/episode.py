"""One editing episode as a resumable state machine.

The harness, not the editor, owns every tool.  Each editor reply must contain exactly one
action block; the first block found is executed and the rest ignored:

  ```python ...```   run code in the weight kernel           (interface = "kernel")
  ```ops [...]```    run v1-style JSON patch ops              (interface = "dsl")
  ```probe {...}```  spend one forward pass on practice data  (both interfaces)
  ```submit {...}``` end the episode with a diagnosis         (both interfaces)

Arms vary three things independently so their effects can be separated:
  probes      supervision / search budget (0 = pure weight reasoning)
  interface   kernel vs dsl (tooling)
  max_turns   interaction budget
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import dsl, kernel
from .probes import ProbeTool, fmt
from .scoring import score
from .targets import Target

FAULT_VOCAB = ["unit_permute", "sign_flip", "dead_units", "rank1_spike", "layer_noise",
               "head_perm", "qk_flip", "readout_scramble", "other"]

BLOCK_RE = re.compile(r"```(python|py|probe|submit|ops)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass
class Arm:
    name: str = "k8"
    probes: int = 8
    interface: str = "kernel"  # kernel | dsl
    max_turns: int = 14
    max_kernel_runs: int = 20
    kernel_timeout_s: int = 60
    reveal_vocab: bool = True
    subset: int = 0  # LLM editors only: run this arm on a fixed hash-ordered subset of N episodes (0 = all)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class EpisodeState:
    turn: int = 0
    kernel_runs: int = 0
    done: bool = False
    end_reason: str = ""
    diagnosis: dict | None = None
    audit_flags: list = field(default_factory=list)
    started: float = field(default_factory=time.time)
    tokens_in: int = 0
    tokens_out: int = 0


class Episode:
    def __init__(self, target: Target, w_fault: dict, truth: list, spec_id: str, arm: Arm,
                 out_dir: Path, probe_seed: int = 0):
        self.t, self.w_fault, self.truth, self.id, self.arm = target, w_fault, truth, spec_id, arm
        self.out = Path(out_dir)
        self.work = self.out / "work"
        self.out.mkdir(parents=True, exist_ok=True)
        if not (self.work / "arch.json").exists():
            kernel.prepare_workdir(self.work, w_fault, target.arch)
        self.probe = ProbeTool(target, w_fault, arm.probes, seed=probe_seed)
        self.state = EpisodeState()
        self.messages: list[dict] = []
        self._dsl_w = {k: v.copy() for k, v in w_fault.items()}
        self._log = open(self.out / "transcript.jsonl", "a", encoding="utf-8")

    # ------------------------------------------------------------------ prompts
    def first_prompt(self) -> str:
        a, t = self.arm, self.t
        shapes = "\n".join(f"  {k}: {list(v.shape)}" for k, v in self.w_fault.items())
        clean_pr = float((t.forward(t.weights, t.splits["practice"].x[:1000]).argmax(-1)
                          == t.splits["practice"].y[:1000]).mean())
        if a.interface == "kernel":
            tool = (
                "TOOL 1 - weight kernel. Reply with one ```python block. It runs in a fresh process whose "
                "working folder persists between runs. Available: numpy as np, scipy, and helpers "
                "ARCH, SHAPES, NAMES, load(name) (your saved version if any, else the weights as handed to you), "
                "original(name) (the weights as handed to you, i.e. ALREADY DAMAGED; the pre-damage weights "
                "are not available anywhere), save(name, array), reset(name), saved(), diff_summary() "
                "(your saved changes relative to the handed-over weights). Only saved tensors are submitted. "
                f"Each run may take up to {a.kernel_timeout_s} s; output is cut at 12,000 characters. "
                f"At most {a.max_kernel_runs} runs. The kernel holds NO data and cannot run the network on "
                "data; gradient libraries are unavailable."
            )
        else:
            tool = "TOOL 1 - JSON patch ops. Reply with one ```ops block containing a JSON list.\n" + dsl.__doc__
        probe = (
            f"TOOL 2 - forward passes. Reply with one ```probe block containing a JSON object. Budget: "
            f"{a.probes} passes. One pass evaluates your CURRENT saved weights (or, with \"state\":\"original\", "
            "the damaged weights as handed to you) on "
            "up to 256 fresh labelled practice examples and returns accuracy, per-class accuracy, loss, and "
            "optionally {\"per_example\": k<=32, \"inputs\": true, \"activations\": true, \"compare\": true, "
            "\"class\": c}. Practice data comes from the training distribution; the final test set is "
            "separate and never shown."
            if a.probes > 0 else
            "TOOL 2 - forward passes: NONE in this condition. You must reason from the weights alone."
        )
        vocab = (f" Use these fault_types where they fit: {FAULT_VOCAB}." if a.reveal_vocab else "")
        return f"""You are editing the weights of a trained neural network directly. No training: you may not
run gradient descent, backpropagation, finite-difference gradient estimation, or any iterative fitting
of weights to a loss. Reason about what the weights compute and change them deliberately.

NETWORK
{t.description}
Tensors (name: shape), weights stored as float32, x @ W convention (row = input unit):
{shapes}

SITUATION
After training, this network was damaged: one or more of its tensors were altered. Before the damage it
reached about {clean_pr:.0%} accuracy on its data; it is now far below that. The damage may be anywhere in
the network, not only the output layer. Your job: restore its accuracy on UNSEEN examples from the same
distribution, while not breaking behaviour that still works. Smaller, targeted edits are preferred.

{tool}

{probe}

TOOL 3 - submit. Reply with one ```submit block containing JSON:
{{"fault_types": [...], "tensors": ["name", ...], "units": [["layer", index], ...], "explanation": "..."}}
"units" lists damaged hidden units or heads as [layer, index] with layer one of
{sorted(self._layer_names())} (for attention heads use ["attn", head]).{vocab}
Your saved weights at that moment are scored. If you run out of turns, your saved weights are scored
with no diagnosis.

RULES: do not implement or simulate the network's forward pass on inputs inside the kernel
(that would be an unbudgeted probe); the probe tool is the only way to evaluate the network.
Exactly one action block per reply; the first block is executed and the rest ignored.
Budget: {a.max_turns} replies in total. Explain your reasoning briefly before each block."""

    def _layer_names(self):
        if self.t.arch["kind"] == "mlp":
            return {f"L{i}" for i in range(1, self.t.arch["depth"] + 1)}
        return {"mlp", "attn"}

    def _status(self):
        s = self.state
        return (f"[reply {s.turn}/{self.arm.max_turns} | kernel runs {s.kernel_runs}/"
                f"{self.arm.max_kernel_runs} | probes {self.probe.used}/{self.arm.probes}]")

    # ------------------------------------------------------------------ protocol
    def start(self) -> str:
        msg = self.first_prompt()
        self.messages = [{"role": "user", "content": msg}]
        self._write({"kind": "prompt", "turn": 0, "content": msg})
        return msg

    def current_weights(self):
        if self.arm.interface == "dsl":
            return self._dsl_w
        return kernel.load_submission(self.work, self.w_fault)

    def step(self, reply: str, usage: dict | None = None) -> str | None:
        """Consume one editor reply; return the next user message, or None when finished."""
        s = self.state
        s.turn += 1
        if usage:
            s.tokens_in += int(usage.get("prompt_tokens", 0) or 0)
            s.tokens_out += int(usage.get("completion_tokens", 0) or 0)
        self.messages.append({"role": "assistant", "content": reply})
        self._write({"kind": "reply", "turn": s.turn, "content": reply, "usage": usage})
        m = BLOCK_RE.search(reply or "")
        if not m:
            result = "No action block found. Reply with exactly one ```python, ```ops, ```probe or ```submit block."
        else:
            kind, body = m.group(1).lower(), m.group(2)
            result = self._act(kind, body)
        if s.done:
            self._write({"kind": "end", "reason": s.end_reason})
            return None
        if s.turn >= self.arm.max_turns:
            s.done, s.end_reason = True, "turn budget exhausted"
            self._write({"kind": "end", "reason": s.end_reason})
            return None
        left = self.arm.max_turns - s.turn
        warn = f"\nOnly {left} reply left: submit now." if left == 1 else ""
        msg = f"{result}\n{self._status()}{warn}"
        self.messages.append({"role": "user", "content": msg})
        self._write({"kind": "tool", "turn": s.turn, "content": msg})
        return msg

    def _act(self, kind, body):
        s, a = self.state, self.arm
        if kind in ("python", "py"):
            if a.interface != "kernel":
                return "The kernel is not available in this condition; use ```ops."
            if s.kernel_runs >= a.max_kernel_runs:
                return "Kernel run budget exhausted."
            s.kernel_runs += 1
            r = kernel.run(body, self.work, timeout=a.kernel_timeout_s)
            if r["audit"]:
                s.audit_flags.append({"turn": s.turn, "flags": r["audit"]})
            self._write({"kind": "kernel", "turn": s.turn, "code": body, **r})
            return r["output"]
        if kind == "ops":
            if a.interface != "dsl":
                return "JSON ops are not available in this condition; use ```python."
            try:
                ops = json.loads(body)
            except json.JSONDecodeError as e:
                return f"ops block is not valid JSON: {e}"
            text, _ = dsl.apply_ops(ops, self._dsl_w, self.w_fault)
            self._write({"kind": "ops", "turn": s.turn, "ops": ops, "out": text[:4000]})
            return text
        if kind == "probe":
            if a.probes == 0:
                return "No forward passes are available in this condition."
            try:
                req = json.loads(body) if body.strip() else {}
            except json.JSONDecodeError as e:
                return f"probe block is not valid JSON: {e} (not counted)"
            try:
                r = self.probe.run(req, self.current_weights())
            except Exception as e:  # malformed request: report to editor, not counted
                return f"probe request failed: {type(e).__name__}: {e} (not counted)"
            self._write({"kind": "probe", "turn": s.turn, "req": req, "result_acc": r.get("accuracy")})
            return fmt(r)
        if kind == "submit":
            try:
                s.diagnosis = json.loads(body)
            except json.JSONDecodeError:
                s.diagnosis = {"explanation": body[:2000], "unparsed": True}
            s.done, s.end_reason = True, "submitted"
            return "submitted"
        return "unknown block"

    # ------------------------------------------------------------------ scoring
    def finish(self, editor_meta: dict | None = None) -> dict:
        w_edit = self.current_weights()
        if self.arm.interface == "dsl":
            np.savez_compressed(self.out / "submission.npz", **w_edit)
        sc = score(self.t, self.w_fault, w_edit, self.truth, self.state.diagnosis)
        st = self.state
        rec = {"episode": self.id, "arm": self.arm.name, "probes_budget": self.arm.probes,
               "interface": self.arm.interface, "turns": st.turn, "kernel_runs": st.kernel_runs,
               "probes_used": self.probe.used, "end_reason": st.end_reason,
               "audit_flags": st.audit_flags, "tokens_in": st.tokens_in, "tokens_out": st.tokens_out,
               "wall_s": round(time.time() - st.started, 1), "labels_revealed": len(self.probe.revealed),
               "families": [tr["family"] for tr in self.truth], **sc}
        if editor_meta:
            rec.update(editor_meta)
        (self.out / "score.json").write_text(json.dumps(rec, indent=1, default=_j))
        self._log.close()
        return rec

    def _write(self, rec):
        rec["t"] = round(time.time(), 2)
        self._log.write(json.dumps(rec, default=_j) + "\n")
        self._log.flush()


def _j(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)
