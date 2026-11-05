"""Non-LLM reference editors.  They define the floor, ceiling and search-only references.

Categories (kept separate in every report):
  reference   noop (floor), oracle (restore clean weights; privileged ceiling)
  search      random_search, es  -- black-box search, one probe per evaluated candidate
  structured_search  random moves from the repair vocabulary (negate/swap units, reset bias,
              remove spike, low-rank denoise, swap heads), greedy-accepted by probes; tests
              whether good primitives plus budget suffice without reading the weights
  heuristic   heuristic_suite -- fixed weight-only repair rules (SVD spike removal, dead-bias
              reset, low-rank denoise); probes only accept or reject candidates
  gradient    grad_matched (trains on k*32 revealed labels), grad_full (2,000 labels).
              These are ordinary gradient training, not weight-space programming; they are
              reported only to anchor what supervision alone buys.

Every scripted editor sees exactly what an LLM editor would: the faulted weights, the
architecture, and a probe function that consumes the same budget.
"""
from __future__ import annotations

import copy

import numpy as np

from ..targets import _train, forward


class Ctx:
    """What a scripted editor may touch."""

    def __init__(self, target, w_fault, probe_tool, rng):
        self._t = target
        self.arch = target.arch
        self.w_fault = w_fault
        self.probe_tool = probe_tool
        self.rng = rng

    @property
    def probes_left(self):
        return self.probe_tool.remaining

    def probe(self, w, n=256):
        r = self.probe_tool.run({"n": n}, w)
        return r.get("accuracy", float("nan"))

    def revealed_labels(self, n):
        """Up to n labelled practice examples (for gradient baselines only)."""
        sp = self._t.splits["practice"]
        idx = self.rng.choice(len(sp.y), min(n, len(sp.y)), replace=False)
        return sp.x[idx], sp.y[idx]


def _cp(w):
    return {k: v.copy() for k, v in w.items()}


def _matrices(arch, w):
    return [k for k, v in w.items() if v.ndim >= 2 and k not in ("pos.W",)]


# --------------------------------------------------------------------------- references

def noop(ctx, **_):
    return _cp(ctx.w_fault)


def oracle(ctx, **_):
    return _cp(ctx._t.weights)


# --------------------------------------------------------------------------- search

def _perturb(ctx, w, scale):
    w = _cp(w)
    name = str(ctx.rng.choice(list(w)))
    a = w[name]
    mask = ctx.rng.random(a.shape) < 0.05
    if not mask.any():
        mask.flat[ctx.rng.integers(a.size)] = True
    a[mask] += (scale * (a.std() + 1e-3) * ctx.rng.standard_normal(mask.sum())).astype(np.float32)
    return w


def random_search(ctx, scale=0.5, **_):
    if ctx.probes_left < 2:
        return _cp(ctx.w_fault)
    best, best_acc = _cp(ctx.w_fault), ctx.probe(ctx.w_fault)
    while ctx.probes_left > 0:
        cand = _perturb(ctx, ctx.w_fault, scale)
        acc = ctx.probe(cand)
        if acc > best_acc:
            best, best_acc = cand, acc
    return best


def es(ctx, scale=0.5, **_):
    """(1+1)-ES with the 1/5th success rule."""
    if ctx.probes_left < 2:
        return _cp(ctx.w_fault)
    cur, cur_acc = _cp(ctx.w_fault), ctx.probe(ctx.w_fault)
    while ctx.probes_left > 0:
        cand = _perturb(ctx, cur, scale)
        acc = ctx.probe(cand)
        if acc > cur_acc:
            cur, cur_acc = cand, acc
            scale *= 1.5
        else:
            scale *= 0.9
    return cur


# --------------------------------------------------------------------------- heuristics

def _candidates(arch, w):
    """Weight-only repair candidates, each with an anomaly score (higher = more suspicious)."""
    out = []
    for name in _matrices(arch, w):
        M = w[name]
        M2 = M.reshape(-1, M.shape[-1])
        U, s, Vt = np.linalg.svd(M2, full_matrices=False)
        # rank-1 spike: top singular value far above the next
        ratio = s[0] / max(s[1], 1e-6)
        w1 = _cp(w)
        w1[name] = (M2 - s[0] * np.outer(U[:, 0], Vt[0]) + s[1] * np.outer(U[:, 0], Vt[0])).reshape(M.shape).astype(np.float32)
        out.append((float(ratio - 1.0), f"spike:{name}", w1))
        # dense noise: spectrum too flat -> low-rank projection keeping 90% energy
        e = np.cumsum(s ** 2) / (s ** 2).sum()
        r = int(np.searchsorted(e, 0.9) + 1)
        flat = r / len(s)
        w2 = _cp(w)
        w2[name] = ((U[:, :r] * s[:r]) @ Vt[:r]).reshape(M.shape).astype(np.float32)
        out.append((float(flat - 0.5), f"denoise:{name}", w2))
    for name, b in w.items():
        if b.ndim != 1 or len(b) < 8:
            continue
        med, mad = np.median(b), np.median(np.abs(b - np.median(b))) + 1e-6
        z = (b - med) / mad
        bad = np.where(z < -6)[0]
        if len(bad):
            w3 = _cp(w)
            w3[name][bad] = med
            out.append((float(-z[bad].mean() / 6), f"bias_reset:{name}:{bad.tolist()}", w3))
    out.sort(key=lambda c: -c[0])
    return out


def heuristic_suite(ctx, max_candidates=24, **_):
    w = _cp(ctx.w_fault)
    if ctx.probes_left == 0:
        # no probes: apply the single most anomalous candidate blindly
        c = _candidates(ctx.arch, w)
        return c[0][2] if c and c[0][0] > 1.0 else w
    best_acc = ctx.probe(w)
    tried = set()
    improved = True
    while improved and ctx.probes_left > 0:
        improved = False
        for sc, tag, cand in _candidates(ctx.arch, w)[:max_candidates]:
            if tag in tried or ctx.probes_left == 0:
                continue
            tried.add(tag)
            acc = ctx.probe(cand)
            if acc > best_acc + 0.01:
                w, best_acc, improved = cand, acc, True
                break
    return w


def _unit_groups(arch, w):
    """(incoming bias name, outgoing matrix name, n units) for every hidden unit group."""
    if arch["kind"] == "mlp":
        g = []
        for i in range(1, arch["depth"] + 1):
            nxt = f"L{i+1}.W" if i < arch["depth"] else "out.W"
            g.append((f"L{i}.b", nxt, arch["sizes"][i]))
        return g
    return [("mlp.b1", "mlp.W2", arch["d_mlp"])]


def _random_move(ctx, w):
    """One random structured repair move from the same vocabulary the heuristics and an
    informed editor would use, but chosen without reading the weights."""
    w = _cp(w)
    arch, rng = ctx.arch, ctx.rng
    groups = _unit_groups(arch, w)
    kinds = ["negate_unit", "swap_units", "reset_bias", "spike", "denoise"]
    if arch["kind"] == "tf":
        kinds += ["swap_heads", "negate_q"]
    k = kinds[rng.integers(len(kinds))]
    if k in ("negate_unit", "swap_units", "reset_bias"):
        b, out, n = groups[rng.integers(len(groups))]
        i, j = rng.choice(n, 2, replace=False)
        if k == "negate_unit":
            w[out][i] *= -1
        elif k == "swap_units":
            w[out][[i, j]] = w[out][[j, i]]
        else:
            w[b][i] = np.median(w[b])
    elif k in ("spike", "denoise"):
        name = _matrices(arch, w)[rng.integers(len(_matrices(arch, w)))]
        M = w[name]; M2 = M.reshape(-1, M.shape[-1])
        U, s, Vt = np.linalg.svd(M2, full_matrices=False)
        if k == "spike":
            M2 = M2 - (s[0] - s[1]) * np.outer(U[:, 0], Vt[0])
        else:
            r = max(1, int(len(s) * rng.uniform(0.2, 0.8)))
            M2 = (U[:, :r] * s[:r]) @ Vt[:r]
        w[name] = M2.reshape(M.shape).astype(np.float32)
    elif k == "swap_heads":
        i, j = rng.choice(arch["heads"], 2, replace=False)
        w["attn.WO"][[i, j]] = w["attn.WO"][[j, i]]
    else:
        w["attn.WQ"][rng.integers(arch["heads"])] *= -1
    return w


def structured_search(ctx, **_):
    """Greedy hill-climb over random structured moves; one probe per candidate."""
    if ctx.probes_left < 2:
        return _cp(ctx.w_fault)
    cur, cur_acc = _cp(ctx.w_fault), ctx.probe(ctx.w_fault)
    while ctx.probes_left > 0:
        cand = _random_move(ctx, cur)
        acc = ctx.probe(cand)
        if acc > cur_acc + 0.005:
            cur, cur_acc = cand, acc
    return cur


# --------------------------------------------------------------------------- gradient refs

def _finetune(ctx, n_labels, steps=400):
    if n_labels <= 0:
        return _cp(ctx.w_fault)
    x, y = ctx.revealed_labels(n_labels)
    a = ctx.arch
    lr = 1e-3 if a["kind"] == "mlp" else 1e-3
    return _train(a, ctx.w_fault, x, y, steps=steps, lr=lr, wd=0.0, batch=min(64, len(y)),
                  seed=int(ctx.rng.integers(1 << 30)), full_batch=len(y) <= 64)


def grad_matched(ctx, probes=0, **_):
    """Gradient fine-tuning on as many labels as an LLM editor could see (probes * 32)."""
    return _finetune(ctx, probes * 32)


def grad_full(ctx, **_):
    return _finetune(ctx, 2000, steps=1500)


SCRIPTED = {
    "noop": ("reference", noop),
    "oracle": ("reference", oracle),
    "random_search": ("search", random_search),
    "es": ("search", es),
    "structured_search": ("search", structured_search),
    "heuristic_suite": ("heuristic", heuristic_suite),
    "grad_matched": ("gradient", grad_matched),
    "grad_full": ("gradient", grad_full),
}
