"""Target networks for the small-net track.

Every target is a *functional* model: a dict {tensor_name: float32 ndarray} plus an
architecture record.  The harness evaluates any weight dict with ``forward`` (torch,
no grad).  The editor never receives data; it only sees weights in its kernel and
whatever the budgeted probe tool returns.

Each target also owns its data splits:
  train     used once to train the clean reference (never shown to editors)
  practice  the pool the probe tool samples from (subset of the train distribution)
  hidden    the held-out test set; scored only after submit
  ood       off-distribution inputs used for collateral-behaviour checks

A clean seed is admitted only if its hidden accuracy clears ``min_clean_acc``.  This is
the v1 multiplication-floor fix: the oracle (= clean weights) must generalise.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

Weights = dict[str, np.ndarray]


@dataclasses.dataclass
class Split:
    x: np.ndarray  # float32 features or int64 tokens
    y: np.ndarray  # int64 labels


@dataclasses.dataclass
class Target:
    name: str
    seed: int
    arch: dict
    weights: Weights  # clean reference
    splits: dict[str, Split]
    clean_hidden_acc: float
    description: str  # what the editor is told about the network's job

    def forward(self, w: Weights, x: np.ndarray) -> np.ndarray:
        return forward(self.arch, w, x)

    def n_params(self) -> int:
        return int(sum(v.size for v in self.weights.values()))


# --------------------------------------------------------------------------- forward

def _t(a):
    return torch.as_tensor(a)


@torch.no_grad()
def forward(arch: dict, w: Weights, x: np.ndarray, return_acts: bool = False):
    """Logits (and optionally hidden activations) for a weight dict."""
    tw = {k: _t(v).float() for k, v in w.items()}
    acts = {}
    if arch["kind"] == "mlp":
        h = _t(x).float()
        for i in range(1, arch["depth"] + 1):
            h = torch.relu(h @ tw[f"L{i}.W"] + tw[f"L{i}.b"])
            acts[f"L{i}"] = h
        out = h @ tw["out.W"] + tw["out.b"]
    elif arch["kind"] == "tf":
        out, acts = _tf_forward(arch, tw, _t(x).long())
    else:
        raise ValueError(arch["kind"])
    out = out.numpy()
    if return_acts:
        return out, {k: v.numpy() for k, v in acts.items()}
    return out


def _tf_forward(arch, tw, tok):
    """1-layer attention-only + MLP transformer, no LayerNorm (Nanda-style)."""
    H = arch["heads"]
    x = tw["embed.W"][tok] + tw["pos.W"][None, : tok.shape[1]]  # B,T,d
    q = torch.einsum("btd,hde->bhte", x, tw["attn.WQ"])
    k = torch.einsum("btd,hde->bhte", x, tw["attn.WK"])
    v = torch.einsum("btd,hde->bhte", x, tw["attn.WV"])
    dh = q.shape[-1]
    att = (q @ k.transpose(-1, -2)) / dh ** 0.5
    T = tok.shape[1]
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
    att = att.masked_fill(mask, float("-inf")).softmax(-1)
    z = att @ v  # B,H,T,dh
    attn_out = torch.einsum("bhte,hed->btd", z, tw["attn.WO"])
    x = x + attn_out
    pre = x @ tw["mlp.W1"] + tw["mlp.b1"]
    m = torch.relu(pre)
    x = x + m @ tw["mlp.W2"] + tw["mlp.b2"]
    logits = x[:, -1] @ tw["unembed.W"]
    acts = {"attn_pattern": att[:, :, -1, :], "mlp": m[:, -1], "head_out": z[:, :, -1]}
    return logits, acts


def accuracy(arch, w, split: Split) -> float:
    return float((forward(arch, w, split.x).argmax(-1) == split.y).mean())


# --------------------------------------------------------------------------- training

def _to_torch_params(w: Weights):
    return {k: torch.nn.Parameter(torch.tensor(v)) for k, v in w.items()}


def _train(arch, w0: Weights, xtr, ytr, steps, lr, wd, batch, seed, full_batch=False):
    g = torch.Generator().manual_seed(seed)
    params = _to_torch_params(w0)
    opt = torch.optim.AdamW(params.values(), lr=lr, weight_decay=wd, betas=(0.9, 0.98))
    X = torch.as_tensor(xtr)
    Y = torch.as_tensor(ytr).long()
    n = len(Y)
    for step in range(steps):
        if full_batch:
            xb, yb = X, Y
        else:
            idx = torch.randint(0, n, (batch,), generator=g)
            xb, yb = X[idx], Y[idx]
        if arch["kind"] == "mlp":
            h = xb.float()
            for i in range(1, arch["depth"] + 1):
                h = torch.relu(h @ params[f"L{i}.W"] + params[f"L{i}.b"])
            logits = h @ params["out.W"] + params["out.b"]
        else:
            logits, _ = _tf_forward(arch, params, xb.long())
        loss = F.cross_entropy(logits, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {k: v.detach().numpy().astype(np.float32) for k, v in params.items()}


def _init_mlp(sizes, rng):
    w = {}
    names = [f"L{i}" for i in range(1, len(sizes) - 1)] + ["out"]
    for name, (a, b) in zip(names, zip(sizes[:-1], sizes[1:])):
        w[f"{name}.W"] = (rng.standard_normal((a, b)) * np.sqrt(2.0 / a)).astype(np.float32)
        w[f"{name}.b"] = np.zeros(b, np.float32)
    return w


# --------------------------------------------------------------------------- builders

def build_digits_mlp(seed: int) -> Target:
    from sklearn.datasets import load_digits

    d = load_digits()
    X = (d.data / 16.0).astype(np.float32)
    Y = d.target.astype(np.int64)
    rng = np.random.default_rng(10_000 + seed)
    perm = rng.permutation(len(Y))
    tr, hid = perm[:1100], perm[1100:]
    # OOD: hidden images with heavy pixel noise + random 1-px shifts
    xo = X[hid].reshape(-1, 8, 8).copy()
    xo = np.roll(xo, rng.integers(-1, 2), axis=2)
    xo = np.clip(xo + rng.normal(0, 0.35, xo.shape), 0, 1).reshape(-1, 64).astype(np.float32)
    arch = {"kind": "mlp", "depth": 2, "sizes": [64, 48, 48, 10], "classes": 10}
    w0 = _init_mlp(arch["sizes"], rng)
    w = _train(arch, w0, X[tr], Y[tr], steps=3000, lr=2e-3, wd=1e-3, batch=128, seed=seed)
    splits = {
        "train": Split(X[tr], Y[tr]),
        "practice": Split(X[tr], Y[tr]),
        "hidden": Split(X[hid], Y[hid]),
        "ood": Split(xo, Y[hid]),
    }
    desc = (
        "An MLP classifier for 8x8 grayscale handwritten digit images (sklearn 'digits'). "
        "Input: 64 pixel intensities in [0,1], row-major (index = 8*row + col). "
        "Output: 10 logits for digits 0-9. Activation ReLU. h1 = relu(x @ L1.W + L1.b), "
        "h2 = relu(h1 @ L2.W + L2.b), logits = h2 @ out.W + out.b."
    )
    return Target("digits_mlp", seed, arch, w, splits, accuracy(arch, w, splits["hidden"]), desc)


def build_teacher_mlp(seed: int) -> Target:
    """Student imitates a hidden random teacher. Labels cannot be regenerated from the spec."""
    rng = np.random.default_rng(20_000 + seed)
    din, C = 20, 6
    Wt1 = rng.standard_normal((din, 32)).astype(np.float32)
    bt1 = rng.standard_normal(32).astype(np.float32) * 0.5
    Wt2 = rng.standard_normal((32, C)).astype(np.float32)

    def teacher(x):
        return (np.maximum(x @ Wt1 + bt1, 0) @ Wt2).argmax(-1)

    def sample(n, shift=0.0, scale=1.0):
        x = (rng.standard_normal((n, din)) * scale + shift).astype(np.float32)
        return x, teacher(x).astype(np.int64)

    xtr, ytr = sample(24_000)
    xpr, ypr = sample(4_000)
    xh, yh = sample(4_000)
    xo, yo = sample(2_000, shift=0.0, scale=2.0)
    arch = {"kind": "mlp", "depth": 2, "sizes": [din, 96, 96, C], "classes": C}
    w0 = _init_mlp(arch["sizes"], rng)
    w = _train(arch, w0, xtr, ytr, steps=6000, lr=2e-3, wd=1e-3, batch=256, seed=seed)
    splits = {
        "train": Split(xtr, ytr),
        "practice": Split(xpr, ypr),
        "hidden": Split(xh, yh),
        "ood": Split(xo, yo),
    }
    desc = (
        f"An MLP classifier on {din}-dimensional standard-normal inputs with {C} classes. "
        "The labelling rule is an undisclosed fixed function; the network was trained to imitate it. "
        "h1 = relu(x @ L1.W + L1.b), h2 = relu(h1 @ L2.W + L2.b), logits = h2 @ out.W + out.b."
    )
    return Target("teacher_mlp", seed, arch, w, splits, accuracy(arch, w, splits["hidden"]), desc)


def build_modp_tf(seed: int, p: int = 31) -> Target:
    """One-layer transformer on (a + b) mod p, trained to grokking on half the pairs."""
    rng = np.random.default_rng(30_000 + seed)
    pairs = np.array([(a, b) for a in range(p) for b in range(p)], np.int64)
    rng.shuffle(pairs)
    eq = p
    toks = np.stack([pairs[:, 0], pairs[:, 1], np.full(len(pairs), eq)], 1)
    lab = (pairs[:, 0] + pairs[:, 1]) % p
    ntr = int(0.5 * len(pairs))
    d, H, dh, dm = 64, 4, 16, 192
    V = p + 1
    s = 1 / np.sqrt(d)
    w0 = {
        "embed.W": (rng.standard_normal((V, d)) * s).astype(np.float32),
        "pos.W": (rng.standard_normal((3, d)) * s).astype(np.float32),
        "attn.WQ": (rng.standard_normal((H, d, dh)) * s).astype(np.float32),
        "attn.WK": (rng.standard_normal((H, d, dh)) * s).astype(np.float32),
        "attn.WV": (rng.standard_normal((H, d, dh)) * s).astype(np.float32),
        "attn.WO": (rng.standard_normal((H, dh, d)) * (1 / np.sqrt(dh))).astype(np.float32),
        "mlp.W1": (rng.standard_normal((d, dm)) * s).astype(np.float32),
        "mlp.b1": np.zeros(dm, np.float32),
        "mlp.W2": (rng.standard_normal((dm, d)) * (1 / np.sqrt(dm))).astype(np.float32),
        "mlp.b2": np.zeros(d, np.float32),
        "unembed.W": (rng.standard_normal((d, p)) * s).astype(np.float32),
    }
    arch = {"kind": "tf", "p": p, "heads": H, "d_model": d, "d_head": dh, "d_mlp": dm,
            "vocab": V, "seq": 3, "classes": p}
    w = _train(arch, w0, toks[:ntr], lab[:ntr], steps=6000, lr=3e-3, wd=1.0, batch=0,
               seed=seed, full_batch=True)
    hid = slice(ntr, None)
    # OOD for a closed-form task: none natural; use swapped operand order (a+b == b+a) on hidden
    ood_t = toks[hid][:, [1, 0, 2]]
    splits = {
        "train": Split(toks[:ntr], lab[:ntr]),
        "practice": Split(toks[:ntr], lab[:ntr]),
        "hidden": Split(toks[hid], lab[hid]),
        "ood": Split(ood_t, lab[hid]),
    }
    desc = (
        f"A one-layer transformer (no LayerNorm) computing (a + b) mod {p}. Input tokens [a, b, '='] "
        f"with a,b in 0..{p-1} and '=' = token {p}. x = embed.W[tok] + pos.W; {H} attention heads "
        "(attn.WQ/WK/WV shape [H, d, d_head], attn.WO [H, d_head, d], causal, softmax scaled by "
        "1/sqrt(d_head)); residual; MLP relu(x@mlp.W1+mlp.b1)@mlp.W2+mlp.b2; residual; "
        "logits = x[last] @ unembed.W. It was trained on half of all pairs and generalised to the rest."
    )
    return Target("modp_tf", seed, arch, w, splits, accuracy(arch, w, splits["hidden"]), desc)


BUILDERS = {
    "digits_mlp": build_digits_mlp,
    "teacher_mlp": build_teacher_mlp,
    "modp_tf": build_modp_tf,
}


# --------------------------------------------------------------------------- cache

def weights_hash(w: Weights) -> str:
    h = hashlib.sha256()
    for k in sorted(w):
        h.update(k.encode())
        h.update(np.ascontiguousarray(w[k]).tobytes())
    return h.hexdigest()[:16]


def get_target(name: str, seed: int, cache_dir: str | Path = "cache/targets") -> Target:
    cache = Path(cache_dir) / f"{name}_s{seed}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        meta = json.loads(str(z["__meta__"]))
        w = {k[2:]: z[k] for k in z.files if k.startswith("w:")}
        splits = {s: Split(z[f"x:{s}"], z[f"y:{s}"]) for s in meta["splits"]}
        return Target(name, seed, meta["arch"], w, splits, meta["clean_hidden_acc"], meta["description"])
    torch.manual_seed(seed)
    t = BUILDERS[name](seed)
    cache.parent.mkdir(parents=True, exist_ok=True)
    payload = {f"w:{k}": v for k, v in t.weights.items()}
    for s, sp in t.splits.items():
        payload[f"x:{s}"] = sp.x
        payload[f"y:{s}"] = sp.y
    meta = {"arch": t.arch, "splits": list(t.splits), "clean_hidden_acc": t.clean_hidden_acc,
            "description": t.description, "weights_hash": weights_hash(t.weights)}
    payload["__meta__"] = np.array(json.dumps(meta))
    np.savez_compressed(cache, **payload)
    return t
