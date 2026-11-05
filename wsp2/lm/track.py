"""LM track: direct weight editing of a small Qwen model (default Qwen/Qwen3.5-0.8B).

Two variants, reported separately and never pooled with the small-net bank:

planted   A calibrated fault is planted in a few mid-layer tensors of the released model
          (rank-1 spike in an MLP down-projection, sign-flipped MLP neurons, or scaled
          attention-head outputs).  The oracle is the released model, so G is normalised
          exactly as in the small-net track and the task is "repair", like v1 and the bank.
native    The released model, unmodified, in thinking mode with a capped token budget: the
          Takehi et al. Experiment 8 setting.  There is no oracle; we report raw accuracy
          change and token-limit hit rate.  Contamination caveat: the editor may already know
          about the published loop-direction edit, so this variant measures "can the editor
          find and apply a known kind of fix", not novel discovery.

Probe = one batched forward call on PRACTICE data (GSM8K train):
  generate        up to 64 prompts, max_new_tokens <= cfg cap; returns accuracy, mean length,
                  token-limit hit rate and up to 4 truncated outputs
  teacher_forced  up to 128 (prompt, continuation) pairs; per-example mean NLL
  activations     residual-stream norms and the top-variance direction summary per layer
Scoring (after submit) uses GSM8K TEST (held out), ARC-Easy log-prob accuracy (retention)
and next-token KL to the released model on neutral text (collateral damage).

This module needs a CUDA GPU for real runs; ``--smoke`` uses a tiny random Qwen3.5 config so
the plumbing can be checked on CPU.  See README "LM track".
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

EDITABLE = re.compile(r"model\.layers\.(\d+)\.(mlp\.(gate_proj|up_proj|down_proj)|self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(?!norm)\w+)\.weight$")


# --------------------------------------------------------------------------- model io

def load_model(model_id: str, device="cuda", dtype="bfloat16", smoke=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if smoke:
        from transformers import AutoConfig
        cfg = AutoConfig.for_model("qwen3_5_text", vocab_size=512, hidden_size=64, intermediate_size=128,
                                   num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                                   head_dim=16, max_position_embeddings=512, tie_word_embeddings=True)
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(cfg).to(torch.float32)
        tok = None
        return model.eval(), tok
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=getattr(torch, dtype)).to(device).eval()
    return model, tok


def editable_names(model):
    return [n for n, _ in model.named_parameters() if EDITABLE.search(n)]


def export_store(model, store: Path):
    """Write every editable tensor once as float16 .npy (the shared read-only base store)."""
    store.mkdir(parents=True, exist_ok=True)
    shapes = {}
    for n, p in model.named_parameters():
        if EDITABLE.search(n):
            f = store / f"{n}.npy"
            if not f.exists():
                np.save(f, p.detach().float().cpu().numpy().astype(np.float16))
            shapes[n] = list(p.shape)
    (store / "shapes.json").write_text(json.dumps(shapes))
    return shapes


def prepare_lm_workdir(work: Path, store: Path, faulted: dict, arch: dict):
    """orig/ = hard links to the base store, except the faulted tensors which are real files."""
    (work / "orig").mkdir(parents=True, exist_ok=True)
    (work / "net").mkdir(exist_ok=True)
    shapes = json.loads((store / "shapes.json").read_text())
    for n in shapes:
        dst = work / "orig" / f"{n}.npy"
        if dst.exists():
            continue
        if n in faulted:
            np.save(dst, faulted[n].astype(np.float16))
        else:
            try:
                os.link(store / f"{n}.npy", dst)
            except OSError:
                shutil.copy(store / f"{n}.npy", dst)
    rec = dict(arch); rec["shapes"] = shapes
    (work / "arch.json").write_text(json.dumps(rec))


def apply_weights(model, tensors: dict):
    import torch
    sd = dict(model.named_parameters())
    with torch.no_grad():
        for n, a in tensors.items():
            sd[n].copy_(torch.as_tensor(a, dtype=sd[n].dtype, device=sd[n].device))


def read_submission(work: Path, names):
    out = {}
    for n in names:
        p = work / "net" / f"{n}.npy"
        if p.exists():
            out[n] = np.load(p)
    return out


# --------------------------------------------------------------------------- faults

def plant_lm(model, family: str, seed: int, severity: float, layers=None):
    """Return {name: faulted array} and a truth record.  Mid layers only by default."""
    rng = np.random.default_rng([seed, zlib.crc32(family.encode()) % 10_000])
    L = model.config.num_hidden_layers
    layers = layers or list(range(L // 3, 2 * L // 3 + 1))
    layer = int(rng.choice(layers))
    sd = dict(model.named_parameters())
    get = lambda n: sd[n].detach().float().cpu().numpy()
    if family == "rank1_spike":
        n = f"model.layers.{layer}.mlp.down_proj.weight"
        W = get(n); s1 = np.linalg.norm(W, 2)
        u = rng.standard_normal(W.shape[0]); u /= np.linalg.norm(u)
        v = rng.standard_normal(W.shape[1]); v /= np.linalg.norm(v)
        W = W + severity * 4 * s1 * np.outer(u, v)
        return {n: W}, {"family": family, "tensors": {n: {"all": True}}, "layer": layer, "severity": severity}
    if family == "sign_flip":
        n = f"model.layers.{layer}.mlp.down_proj.weight"
        W = get(n); m = max(1, int(severity * 0.05 * W.shape[1]))
        idx = np.sort(rng.choice(W.shape[1], m, replace=False))
        W[:, idx] *= -1
        return {n: W}, {"family": family, "tensors": {n: {"cols": idx.tolist()}}, "layer": layer,
                        "units": idx.tolist(), "severity": severity}
    if family == "head_scale":
        cands = [k for k in sd if k.startswith(f"model.layers.{layer}.self_attn.o_proj.weight")]
        if not cands:  # linear-attention layer: walk to the nearest full-attention layer
            for l2 in sorted(range(L), key=lambda z: abs(z - layer)):
                cands = [k for k in sd if k.startswith(f"model.layers.{l2}.self_attn.o_proj.weight")]
                if cands:
                    layer = l2; break
        n = cands[0]
        W = get(n)
        hd = model.config.head_dim; H = W.shape[1] // hd
        heads = np.sort(rng.choice(H, max(1, int(round(severity * H / 2))), replace=False))
        for h in heads:
            W[:, h * hd:(h + 1) * hd] *= -3.0
        return {n: W}, {"family": family, "tensors": {n: {"heads": heads.tolist()}}, "layer": layer,
                        "units": heads.tolist(), "severity": severity}
    raise ValueError(family)


# --------------------------------------------------------------------------- data

def gsm8k(split: str, n: int, seed: int):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split=split)
    idx = np.random.default_rng(seed).choice(len(ds), min(n, len(ds)), replace=False)
    return [{"q": ds[int(i)]["question"], "a": ds[int(i)]["answer"].split("####")[-1].strip().replace(",", ""),
             "sol": ds[int(i)]["answer"]} for i in idx]


def arc_easy(n: int, seed: int):
    from datasets import load_dataset
    ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    idx = np.random.default_rng(seed).choice(len(ds), min(n, len(ds)), replace=False)
    return [ds[int(i)] for i in idx]


def neutral_text(n: int, seed: int):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    texts = [t for t in ds["text"] if len(t) > 400]
    idx = np.random.default_rng(seed).choice(len(texts), min(n, len(texts)), replace=False)
    return [texts[int(i)][:1500] for i in idx]


NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def extract_answer(text: str):
    m = re.search(r"\\boxed\{([^}]*)\}", text)
    if m:
        s = m.group(1)
    else:
        tail = text.split("</think>")[-1]
        nums = NUM_RE.findall(tail.replace(",", ""))
        s = nums[-1] if nums else ""
    s = s.replace(",", "").strip()
    try:
        return str(float(s)).rstrip("0").rstrip(".")
    except ValueError:
        return s


def norm_num(s):
    try:
        return str(float(s)).rstrip("0").rstrip(".")
    except ValueError:
        return s


# --------------------------------------------------------------------------- generation / scoring

@dataclass
class GenCfg:
    max_new_tokens: int = 2048
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    thinking: bool = True
    batch: int = 16


def _prompt(tok, q, thinking):
    msgs = [{"role": "user", "content": q + "\nPlease reason step by step, and put your final answer within \\boxed{}."}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)


def generate(model, tok, items, g: GenCfg, seed=0):
    import torch
    torch.manual_seed(seed)
    outs = []
    tok.padding_side = "left"
    for i in range(0, len(items), g.batch):
        chunk = items[i:i + g.batch]
        enc = tok([_prompt(tok, it["q"], g.thinking) for it in chunk], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            o = model.generate(**enc, max_new_tokens=g.max_new_tokens, do_sample=g.temperature > 0,
                               temperature=g.temperature, top_p=g.top_p, top_k=g.top_k)
        for j, it in enumerate(chunk):
            gen = o[j, enc["input_ids"].shape[1]:]
            n_tok = int((gen != tok.pad_token_id).sum())
            text = tok.decode(gen, skip_special_tokens=True)
            outs.append({"text": text, "tokens": n_tok, "hit_limit": n_tok >= g.max_new_tokens,
                         "correct": extract_answer(text) == norm_num(it["a"])})
    return outs


def nll(model, tok, pairs, batch=8):
    """Mean NLL of continuation given prompt, per pair."""
    import torch
    import torch.nn.functional as F
    res = []
    for i in range(0, len(pairs), batch):
        for p, c in pairs[i:i + batch]:
            ids_p = tok(p, return_tensors="pt").input_ids
            ids_c = tok(c, return_tensors="pt", add_special_tokens=False).input_ids
            ids = torch.cat([ids_p, ids_c], 1).to(model.device)
            with torch.no_grad():
                lg = model(ids).logits[0, ids_p.shape[1] - 1:-1].float()
            res.append(float(F.cross_entropy(lg, ids[0, ids_p.shape[1]:])))
    return res


def arc_acc(model, tok, items):
    correct = 0
    for it in items:
        q = it["question"] + "\nAnswer:"
        scores = nll(model, tok, [(q, " " + t) for t in it["choices"]["text"]])
        pred = it["choices"]["label"][int(np.argmin(scores))]
        correct += pred == it["answerKey"]
    return correct / max(len(items), 1)


def kl_to_ref(model, ref_logits_list, tok, texts):
    import torch
    import torch.nn.functional as F
    kls = []
    for t, ref in zip(texts, ref_logits_list):
        ids = tok(t, return_tensors="pt", truncation=True, max_length=256).input_ids.to(model.device)
        with torch.no_grad():
            lg = model(ids).logits[0].float()
        kls.append(float(F.kl_div(F.log_softmax(lg, -1), F.log_softmax(ref.to(lg.device), -1),
                                  log_target=True, reduction="batchmean")))
    return float(np.mean(kls))
