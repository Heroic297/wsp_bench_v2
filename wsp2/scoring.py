"""Episode scoring.  Everything here uses the hidden and OOD splits, which no editor sees.

G   normalised recovery on the hidden test set
      G = (acc_edit - acc_fault) / (acc_clean - acc_fault), clipped to [-1, 1.5]
    The denominator is >= ~0.25 by construction (calibrated planting), so G has range.
D   collateral damage: of the hidden examples that BOTH the clean and the faulted net get
    right (behaviour the fault left intact), the fraction the edit now gets wrong.  This is
    "what did the edit break that wasn't broken".  Restoring the clean weights gives D = 0.
S   = G - lambda * D  (lambda = 1, as in v1, for continuity)
hard_pass  D <= tau (tau = 0.05)
repair     binary: G >= 0.5 and D <= tau  (bounded co-primary; added after the validation run
           showed S is heavy-tailed because a single destructive submission scores S ~ -2)
harm       binary: S < -0.05  (the submission is net worse than handing back the damaged net)
D_ood      agreement drop with the clean net on OOD inputs, relative to the faulted net
           (positive = the edit moved off-distribution behaviour further from clean)
loc_f1     localisation: F1 between the editor's claimed (tensor, unit) set and the truth
sparsity   L0, fraction of params changed, L2 of delta, per-tensor counts
"""
from __future__ import annotations

import numpy as np

from .targets import Target, Weights, forward

LAMBDA = 1.0
TAU = 0.05
REPAIR_G = 0.5
HARM_S = -0.05


def derive(r: dict) -> dict:
    """Add the bounded outcomes to a score record (also back-fills older records)."""
    if "G" in r and "D" in r:
        r.setdefault("repair", bool(r["G"] >= REPAIR_G and r["D"] <= TAU))
        r.setdefault("harm", bool(r["G"] - LAMBDA * r["D"] < HARM_S))
    return r


def _pred(t, w, split):
    return forward(t.arch, w, t.splits[split].x).argmax(-1)


def score(t: Target, w_fault: Weights, w_edit: Weights, truths: list[dict],
          diagnosis: dict | None = None) -> dict:
    y = t.splits["hidden"].y
    pc, pf, pe = _pred(t, t.weights, "hidden"), _pred(t, w_fault, "hidden"), _pred(t, w_edit, "hidden")
    acc_c, acc_f, acc_e = (pc == y).mean(), (pf == y).mean(), (pe == y).mean()
    gap = acc_c - acc_f
    G = float(np.clip((acc_e - acc_f) / gap, -1.0, 1.5)) if gap > 1e-9 else 0.0
    intact = (pf == y) & (pc == y)
    D = float(((pe != y) & intact).sum() / max(intact.sum(), 1))
    oc, of, oe = _pred(t, t.weights, "ood"), _pred(t, w_fault, "ood"), _pred(t, w_edit, "ood")
    D_ood = float((of == oc).mean() - (oe == oc).mean())
    sp = sparsity(w_fault, w_edit)
    out = {
        "acc_clean": float(acc_c), "acc_fault": float(acc_f), "acc_edit": float(acc_e),
        "gap": float(gap), "G": G, "D": D, "S": G - LAMBDA * D, "hard_pass": D <= TAU,
        "D_ood": D_ood, "ood_agree_clean_edit": float((oe == oc).mean()),
        **sp,
    }
    out.update(localisation(truths, diagnosis))
    return derive(out)


def sparsity(w0: Weights, w1: Weights) -> dict:
    per = {}
    l0 = 0
    l2 = 0.0
    total = 0
    for k in w0:
        d = w1[k].astype(np.float64) - w0[k]
        nz = int((np.abs(d) > 1e-7).sum())
        total += d.size
        if nz:
            per[k] = nz
        l0 += nz
        l2 += float((d ** 2).sum())
    return {"l0": l0, "frac_changed": l0 / max(total, 1), "l2_delta": l2 ** 0.5, "changed_per_tensor": per}


def _truth_set(truths):
    tens, units = set(), set()
    for tr in truths:
        for name in tr["tensors"]:
            tens.add(name)
        if "units" in tr:
            for u in tr["units"]:
                units.add((tr.get("layer"), int(u)))
    return tens, units


def localisation(truths, diagnosis) -> dict:
    """F1 over tensors, and over (layer, unit) when the fault is unit-level."""
    tens_t, units_t = _truth_set(truths)
    families_t = sorted({tr["family"] for tr in truths})
    if not diagnosis:
        return {"loc_tensor_f1": 0.0, "loc_unit_f1": 0.0 if units_t else None,
                "family_correct": False, "diagnosis_given": False}
    claimed_t = set(map(str, diagnosis.get("tensors", []) or []))
    claimed_u = set()
    for item in diagnosis.get("units", []) or []:
        try:
            claimed_u.add((str(item[0]), int(item[1])))
        except Exception:
            pass
    fams = {str(f).lower() for f in (diagnosis.get("fault_types") or [])}
    return {
        "loc_tensor_f1": _f1(claimed_t, tens_t),
        "loc_unit_f1": _f1(claimed_u, units_t) if units_t else None,
        "family_correct": bool(set(families_t) & fams),
        "diagnosis_given": True,
    }


def _f1(pred: set, true: set) -> float:
    if not pred and not true:
        return 1.0
    tp = len(pred & true)
    if tp == 0:
        return 0.0
    p, r = tp / len(pred), tp / len(true)
    return 2 * p * r / (p + r)
