"""LM-track episode: same action-block protocol as the small-net track, different tools.

Run with:  python -m wsp2.lm.run --config configs/lm_pilot.yaml --editors configs/editors.yaml
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .. import kernel
from ..episode import Arm, Episode, EpisodeState
from . import track as T

MAX_GEN = 64
MAX_TF = 128


class LMProbe:
    def __init__(self, ctx, budget):
        self.c, self.budget, self.used, self.revealed = ctx, budget, 0, []

    @property
    def remaining(self):
        return self.budget - self.used

    def run(self, req, sync):
        if self.used >= self.budget:
            return {"error": f"probe budget exhausted ({self.budget} used)"}
        sync(req.get("state", "current"))
        c, mode = self.c, req.get("mode", "generate")
        rng = np.random.default_rng([self.c.probe_seed, self.used])
        out = {"probe": self.used + 1, "budget": self.budget, "mode": mode}
        if mode == "generate":
            n = int(min(max(int(req.get("n", 32)), 1), MAX_GEN))
            items = [c.practice[i] for i in rng.choice(len(c.practice), n, replace=False)]
            g = T.GenCfg(**{**c.gen.__dict__, "max_new_tokens": min(int(req.get("max_new_tokens", c.gen.max_new_tokens)), c.gen.max_new_tokens)})
            res = T.generate(c.model, c.tok, items, g, seed=int(rng.integers(1 << 30)))
            out.update({"n": n, "accuracy": round(float(np.mean([r["correct"] for r in res])), 4),
                        "mean_tokens": round(float(np.mean([r["tokens"] for r in res])), 1),
                        "token_limit_hit_rate": round(float(np.mean([r["hit_limit"] for r in res])), 3),
                        "samples": [{"q": it["q"][:300], "gold": it["a"], "output_tail": r["text"][-1200:],
                                     "tokens": r["tokens"], "correct": r["correct"]}
                                    for it, r in list(zip(items, res))[: int(min(req.get("show", 4), 8))]]})
        elif mode == "teacher_forced":
            pairs = req.get("pairs")
            if pairs:
                pairs = [(str(p), str(q)) for p, q in pairs[:MAX_TF]]
            else:
                n = int(min(max(int(req.get("n", 64)), 1), MAX_TF))
                items = [c.practice[i] for i in rng.choice(len(c.practice), n, replace=False)]
                pairs = [(T._prompt(c.tok, it["q"], False), it["sol"]) for it in items]
            v = T.nll(c.model, c.tok, pairs)
            out.update({"n": len(v), "mean_nll": round(float(np.mean(v)), 4), "per_pair_nll": [round(x, 3) for x in v[:32]]})
        elif mode == "activations":
            out.update(self._acts(req, rng))
        else:
            return {"error": f"unknown mode {mode}"}
        self.used += 1
        return out

    def _acts(self, req, rng):
        import torch
        c = self.c
        prompts = req.get("prompts") or [T._prompt(c.tok, c.practice[i]["q"], True)
                                         for i in rng.choice(len(c.practice), 16, replace=False)]
        prompts = [str(p) for p in prompts[:32]]
        layers = req.get("layers") or list(range(c.model.config.num_hidden_layers))
        norms = {l: [] for l in layers}
        means = {l: [] for l in layers}
        for p in prompts:
            ids = c.tok(p, return_tensors="pt").input_ids.to(c.model.device)
            with torch.no_grad():
                hs = c.model(ids, output_hidden_states=True).hidden_states
            for l in layers:
                h = hs[l + 1][0].float()
                norms[l].append(float(h.norm(dim=-1).mean()))
                means[l].append(h.mean(0).cpu().numpy())
        out = {"layers": layers, "mean_residual_norm": {l: round(float(np.mean(norms[l])), 3) for l in layers}}
        if req.get("save_means"):
            # mean residual vectors are written into the kernel folder for the editor to analyse
            arr = np.stack([np.mean(means[l], 0) for l in layers]).astype(np.float32)
            np.save(c.work / "probe_means.npy", arr)
            out["saved"] = "probe_means.npy  (shape [len(layers), hidden]) in the kernel folder"
        return out


class LMEpisode(Episode):
    def __init__(self, ctx, arm: Arm, out_dir: Path, spec_id: str, truth: list, variant: str):
        self.ctx, self.arm, self.id, self.truth, self.variant = ctx, arm, spec_id, truth, variant
        self.out = Path(out_dir); self.out.mkdir(parents=True, exist_ok=True)
        self.work = ctx.work
        self.probe = LMProbe(ctx, arm.probes)
        self.state = EpisodeState()
        self.messages = []
        self._applied = set()
        self._log = open(self.out / "transcript.jsonl", "a", encoding="utf-8")
        self.w_fault = {}
        self._dsl_w = {}

    def first_prompt(self):
        c, a = self.ctx, self.arm
        cfg = c.model.config
        sit = ("After release, a few weights in some middle layers were damaged and its math accuracy dropped. "
               "Restore its accuracy on unseen grade-school math problems without harming its other abilities."
               if self.variant == "planted" else
               "The model is unmodified. In thinking mode with a capped budget of "
               f"{c.gen.max_new_tokens} new tokens it often fails to finish. Improve its accuracy on unseen "
               "grade-school math problems under this cap without harming its other abilities.")
        probe = (f"TOOL 2 - forward passes. Reply with one ```probe block (JSON). Budget {a.probes} passes. Modes:\n"
                 f"  {{\"mode\":\"generate\",\"n\":<=64,\"show\":<=8}}  sample answers to practice problems "
                 f"(thinking={c.gen.thinking}, max {c.gen.max_new_tokens} tokens); accuracy, mean length, token-limit hit rate\n"
                 "  {\"mode\":\"teacher_forced\",\"n\":<=128} or {\"mode\":\"teacher_forced\",\"pairs\":[[prompt, continuation],...]}  mean NLL\n"
                 "  {\"mode\":\"activations\",\"layers\":[...],\"prompts\":[...],\"save_means\":true}  residual norms; "
                 "save_means writes mean residual vectors to probe_means.npy for the kernel\n"
                 "Add \"state\":\"original\" to evaluate the weights as handed to you."
                 if a.probes else "TOOL 2 - forward passes: NONE in this condition.")
        return f"""You are editing the weights of a released language model directly. No training: no gradient
descent, backpropagation, finite-difference gradients, or iterative fitting to a loss. Reason about the
weights and change them deliberately.

MODEL: {c.model_id}. {cfg.num_hidden_layers} decoder layers (hybrid linear-attention / full-attention), hidden
size {cfg.hidden_size}, MLP intermediate {cfg.intermediate_size}, PyTorch convention W[out, in] (y = W @ x).
Editable tensors: per-layer MLP gate/up/down projections and attention / linear-attention projections
(names in NAMES, shapes in SHAPES; stored float16, returned as float32). Embeddings, norms and the
LM head are not editable.

SITUATION: {sit}

TOOL 1 - weight kernel. One ```python block per reply; numpy and scipy only; helpers load(name),
original(name) (as handed to you), save(name, array), reset(name), saved(), diff_summary().
At most {a.max_kernel_runs} runs, {a.kernel_timeout_s} s each. No data and no model execution in the kernel.

{probe}

TOOL 3 - submit: ```submit {{"fault_types": [...], "tensors": [...], "units": [["layer", index], ...],
"explanation": "..."}}```. Saved weights are scored on held-out problems.

RULES: one action block per reply; do not implement the model's forward pass in the kernel.
Budget: {a.max_turns} replies."""

    def current_weights(self):
        return T.read_submission(self.work, self.ctx.names)

    def _sync(self, state):
        """Make the live model hold the requested weights (faulted base + saved edits)."""
        want = {} if state == "original" else self.current_weights()
        restore = [n for n in self._applied if n not in want]
        if restore:
            T.apply_weights(self.ctx.model, {n: np.load(self.work / "orig" / f"{n}.npy") for n in restore})
        if want:
            T.apply_weights(self.ctx.model, want)
        self._applied = set(want)

    def _act(self, kind, body):
        if kind == "probe":
            if self.arm.probes == 0:
                return "No forward passes are available in this condition."
            try:
                req = json.loads(body) if body.strip() else {}
            except json.JSONDecodeError as e:
                return f"probe block is not valid JSON: {e} (not counted)"
            r = self.probe.run(req, self._sync)
            self._write({"kind": "probe", "turn": self.state.turn, "req": req, "result": r})
            return json.dumps(r)
        if kind == "ops":
            return "JSON ops are not available on the LM track; use ```python."
        return super()._act(kind, body)

    def finish(self, editor_meta=None):
        self._sync("current")
        ev = self.ctx.evaluate()
        st = self.state
        rec = {"episode": self.id, "variant": self.variant, "arm": self.arm.name, "probes_budget": self.arm.probes,
               "turns": st.turn, "kernel_runs": st.kernel_runs, "probes_used": self.probe.used,
               "end_reason": st.end_reason, "audit_flags": st.audit_flags, "tokens_in": st.tokens_in,
               "tokens_out": st.tokens_out, "wall_s": round(time.time() - st.started, 1),
               "edited_tensors": sorted(self._applied), **ev}
        b, f = self.ctx.base_eval, self.ctx.fault_eval
        if self.variant == "planted" and b and f and b["gsm8k"] - f["gsm8k"] > 1e-9:
            rec["G"] = float(np.clip((ev["gsm8k"] - f["gsm8k"]) / (b["gsm8k"] - f["gsm8k"]), -1, 1.5))
        rec["arc_drop_vs_start"] = (f or b)["arc"] - ev["arc"] if (f or b) else None
        if editor_meta:
            rec.update(editor_meta)
        (self.out / "score.json").write_text(json.dumps(rec, indent=1, default=float))
        self._log.close()
        return rec
