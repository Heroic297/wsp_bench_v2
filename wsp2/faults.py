"""Planted fault families.

v1 used one family (readout-row scramble), which rewarded ``set_row`` and saturated.
v2 plants faults throughout the network, at calibrated severity, and records the exact
ground truth so we can score *localisation* separately from accuracy recovery.

Families are chosen so that they differ in how much they reward reading the weights
versus searching with probes:

  readout_scramble  last-layer columns shuffled (v1 continuity; smoke only)
  unit_permute      outgoing weights of m hidden units permuted (combinatorial; search-hard,
                    but leaves weight-space fingerprints such as in/out norm imbalance)
  sign_flip         outgoing weights of m hidden units negated
  dead_units        m hidden units silenced by a large negative bias (original bias lost,
                    so recovery is partial unless the editor infers a good value)
  rank1_spike       W += a*s1*u v^T on one matrix (spectral fingerprint; search-hard)
  layer_noise       dense Gaussian noise on one matrix (irreversible; graded partial credit
                    via denoising, no exact answer)
  head_perm         (transformer) attention-head output blocks permuted
  qk_flip           (transformer) one head's query map negated

Each fault draws its own location.  Severity is raised until the faulted model loses at
least ``min_gap`` absolute accuracy on the *practice* pool (never the hidden set).
"""
from __future__ import annotations

import copy
import zlib

import numpy as np

from .targets import Target, Weights, accuracy, forward

MLP_FAMILIES = ["unit_permute", "sign_flip", "dead_units", "rank1_spike", "layer_noise"]
TF_FAMILIES = ["unit_permute", "sign_flip", "dead_units", "rank1_spike", "layer_noise",
               "head_perm", "qk_flip"]
SMOKE_FAMILIES = ["readout_scramble"]


def _derangement(m, rng):
    while True:
        p = rng.permutation(m)
        if m < 2 or np.all(p != np.arange(m)):
            return p


def _hidden_layers(t: Target):
    """(unit-group name, incoming W, incoming b, outgoing W, n_units)."""
    a = t.arch
    if a["kind"] == "mlp":
        out = []
        for i in range(1, a["depth"] + 1):
            nxt = f"L{i+1}.W" if i < a["depth"] else "out.W"
            out.append((f"L{i}", f"L{i}.W", f"L{i}.b", nxt, a["sizes"][i]))
        return out
    return [("mlp", "mlp.W1", "mlp.b1", "mlp.W2", a["d_mlp"])]


def _matrices(t: Target):
    a = t.arch
    if a["kind"] == "mlp":
        return [f"L{i}.W" for i in range(1, a["depth"] + 1)] + ["out.W"]
    return ["mlp.W1", "mlp.W2", "attn.WV", "attn.WO"]


# --------------------------------------------------------------------------- families

def f_readout_scramble(t, w, s, rng):
    name = "out.W" if t.arch["kind"] == "mlp" else "unembed.W"
    C = w[name].shape[1]
    m = max(2, int(round(s * C)))
    cls = np.sort(rng.choice(C, m, replace=False))
    p = _derangement(m, rng)
    w[name][:, cls] = w[name][:, cls[p]]
    touched = {name: {"cols": cls.tolist()}}
    if t.arch["kind"] == "mlp":
        w["out.b"][cls] = w["out.b"][cls[p]]
        touched["out.b"] = {"idx": cls.tolist()}
    return {"family": "readout_scramble", "tensors": touched, "detail": {"perm": p.tolist()}}


def f_unit_permute(t, w, s, rng):
    grp, _, _, nxt, n = _pick_layer(t, rng)
    m = max(2, int(round(s * n)))
    units = np.sort(rng.choice(n, m, replace=False))
    p = _derangement(m, rng)
    w[nxt][units] = w[nxt][units[p]]
    return {"family": "unit_permute", "layer": grp, "units": units.tolist(),
            "tensors": {nxt: {"rows": units.tolist()}}, "detail": {"perm": p.tolist()}}


def f_sign_flip(t, w, s, rng):
    grp, _, _, nxt, n = _pick_layer(t, rng)
    m = max(1, int(round(s * n)))
    units = np.sort(rng.choice(n, m, replace=False))
    w[nxt][units] *= -1
    return {"family": "sign_flip", "layer": grp, "units": units.tolist(),
            "tensors": {nxt: {"rows": units.tolist()}}}


def f_dead_units(t, w, s, rng):
    grp, win, bname, _, n = _pick_layer(t, rng)
    # silence units that are actually used: choose among units active on >10% of practice
    _, acts = forward(t.arch, w, t.splits["practice"].x[:512], return_acts=True)
    key = grp if t.arch["kind"] == "mlp" else "mlp"
    a = acts[key]
    used = np.where((a > 0).mean(0) > 0.1)[0]
    pool = used if len(used) >= 2 else np.arange(n)
    m = max(1, min(len(pool), int(round(s * n))))
    units = np.sort(rng.choice(pool, m, replace=False))
    peak = a[:, units].max(0)
    w[bname][units] = w[bname][units] - (peak + 1.0 + 3 * np.abs(w[bname][units]))
    return {"family": "dead_units", "layer": grp, "units": units.tolist(),
            "tensors": {bname: {"idx": units.tolist()}}}


def f_rank1_spike(t, w, s, rng):
    name = str(rng.choice(_matrices(t)))
    M = w[name]
    M2 = M.reshape(-1, M.shape[-1]) if M.ndim == 3 else M
    s1 = np.linalg.svd(M2, compute_uv=False)[0]
    u = rng.standard_normal(M2.shape[0]); u /= np.linalg.norm(u)
    v = rng.standard_normal(M2.shape[1]); v /= np.linalg.norm(v)
    alpha = 0.5 + 7.5 * s
    M2 = M2 + (alpha * s1 * np.outer(u, v)).astype(np.float32)
    w[name] = M2.reshape(M.shape).astype(np.float32)
    return {"family": "rank1_spike", "tensors": {name: {"all": True}},
            "detail": {"alpha": alpha, "s1": float(s1)}}


def f_layer_noise(t, w, s, rng):
    name = str(rng.choice(_matrices(t)))
    sigma = 0.3 + 2.7 * s
    w[name] = (w[name] + sigma * w[name].std() * rng.standard_normal(w[name].shape)).astype(np.float32)
    return {"family": "layer_noise", "tensors": {name: {"all": True}}, "detail": {"sigma": sigma}}


def f_head_perm(t, w, s, rng):
    H = t.arch["heads"]
    m = max(2, int(round(s * H)))
    heads = np.sort(rng.choice(H, m, replace=False))
    p = _derangement(m, rng)
    w["attn.WO"][heads] = w["attn.WO"][heads[p]]
    return {"family": "head_perm", "layer": "attn", "units": heads.tolist(),
            "tensors": {"attn.WO": {"heads": heads.tolist()}}, "detail": {"perm": p.tolist()}}


def f_qk_flip(t, w, s, rng):
    H = t.arch["heads"]
    m = max(1, int(round(s * H)))
    heads = np.sort(rng.choice(H, m, replace=False))
    w["attn.WQ"][heads] *= -1
    return {"family": "qk_flip", "layer": "attn", "units": heads.tolist(),
            "tensors": {"attn.WQ": {"heads": heads.tolist()}}}


FAMILIES = {
    "readout_scramble": f_readout_scramble,
    "unit_permute": f_unit_permute,
    "sign_flip": f_sign_flip,
    "dead_units": f_dead_units,
    "rank1_spike": f_rank1_spike,
    "layer_noise": f_layer_noise,
    "head_perm": f_head_perm,
    "qk_flip": f_qk_flip,
}


def _pick_layer(t, rng):
    layers = _hidden_layers(t)
    return layers[rng.integers(len(layers))]


# --------------------------------------------------------------------------- calibrated planting

SEVERITY_GRID = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0]


def plant(t: Target, families: list[str], fault_seed: int, min_gap: float = 0.25,
          max_gap: float | None = None, start_sev: float = 0.0):
    """Plant one or more faults; raise severity until practice-accuracy gap >= min_gap.

    Location draws are fixed by ``fault_seed`` so severity is the only thing that moves.
    Returns (faulted weights, truth list, practice gap) or None if no severity qualifies.
    """
    clean_acc = accuracy(t.arch, t.weights, t.splits["practice"])
    for sev in [s for s in SEVERITY_GRID if s >= start_sev]:
        w = copy.deepcopy(t.weights)
        truths = []
        for j, fam in enumerate(families):
            rng = np.random.default_rng([fault_seed, j, zlib.crc32(fam.encode()) % 10_000])
            truths.append(FAMILIES[fam](t, w, sev, rng))
            truths[-1]["severity"] = sev
        gap = clean_acc - accuracy(t.arch, w, t.splits["practice"])
        if gap >= min_gap and (max_gap is None or gap <= max_gap):
            return w, truths, float(gap)
    return None


def touched_tensors(truths) -> set[str]:
    return {k for tr in truths for k in tr["tensors"]}
