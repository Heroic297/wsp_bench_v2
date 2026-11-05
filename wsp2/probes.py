"""The budgeted forward-pass ("probe") tool.

One probe = one forward pass of ONE weight state over up to ``max_n`` practice examples.
It is the only channel through which an editor gets label information, so the probe
budget is a hard cap on supervision.  Search baselines pay the same price per candidate.

Request JSON (all fields optional):
  {"n": 128,                 # examples, <= max_n
   "state": "current",       # "current" (saved edits) or "original" (the faulted net as given)
   "class": 3,               # restrict to examples of one class
   "per_example": 16,        # rows of (id, label, pred, top logits), <= max_rows
   "inputs": false,          # include raw inputs for the per-example rows (<= 8 rows)
   "activations": true,      # per-unit activation stats for every hidden layer on this batch
   "compare": true}          # also report agreement with the original net on the same batch
"""
from __future__ import annotations

import json

import numpy as np

from .targets import Target, Weights, forward

MAX_N = 256
MAX_ROWS = 32


class ProbeTool:
    def __init__(self, target: Target, w_original: Weights, budget: int, seed: int,
                 max_n: int = MAX_N, max_rows: int = MAX_ROWS):
        self.t = target
        self.w0 = w_original
        self.budget = budget
        self.used = 0
        self.max_n = max_n
        self.max_rows = max_rows
        self.rng = np.random.default_rng(seed)
        self.revealed: list[int] = []  # practice indices whose labels were shown per-example
        self.log: list[dict] = []

    @property
    def remaining(self):
        return self.budget - self.used

    def _sample(self, n, cls=None):
        y = self.t.splits["practice"].y
        pool = np.arange(len(y)) if cls is None else np.where(y == cls)[0]
        n = min(n, len(pool))
        return self.rng.choice(pool, n, replace=False)

    def run(self, req: dict, w_current: Weights) -> dict:
        if self.used >= self.budget:
            return {"error": f"probe budget exhausted ({self.budget} used)"}
        n = int(min(max(int(req.get("n", 128)), 1), self.max_n))
        cls = req.get("class")
        idx = self._sample(n, None if cls is None else int(cls))
        sp = self.t.splits["practice"]
        x, y = sp.x[idx], sp.y[idx]
        w = self.w0 if req.get("state") == "original" else w_current
        logits, acts = forward(self.t.arch, w, x, return_acts=True)
        pred = logits.argmax(-1)
        C = self.t.arch["classes"]
        out = {"probe": self.used + 1, "budget": self.budget, "n": int(len(idx)),
               "accuracy": round(float((pred == y).mean()), 4),
               "mean_ce_loss": round(float(_ce(logits, y)), 4)}
        if C <= 12:
            out["per_class_acc"] = {int(c): round(float((pred[y == c] == c).mean()), 3)
                                    for c in range(C) if (y == c).any()}
            out["pred_histogram"] = np.bincount(pred, minlength=C).tolist()
        else:
            pc = [(int(c), float((pred[y == c] == c).mean())) for c in range(C) if (y == c).any()]
            pc.sort(key=lambda z: z[1])
            out["worst_classes"] = [[c, round(a, 3)] for c, a in pc[:8]]
            out["pred_histogram_top"] = np.bincount(pred, minlength=C).argsort()[::-1][:8].tolist()
        if req.get("compare"):
            p0 = forward(self.t.arch, self.w0, x).argmax(-1)
            out["original_accuracy_same_batch"] = round(float((p0 == y).mean()), 4)
            out["agreement_with_original"] = round(float((p0 == pred).mean()), 4)
        k = int(min(int(req.get("per_example", 0)), self.max_rows, len(idx)))
        if k > 0:
            rows = []
            for j in range(k):
                top = np.argsort(logits[j])[::-1][:3]
                r = {"id": int(idx[j]), "label": int(y[j]), "pred": int(pred[j]),
                     "top3": [[int(c), round(float(logits[j, c]), 3)] for c in top]}
                if req.get("inputs") and j < 8:
                    r["x"] = np.round(x[j], 3).tolist()
                rows.append(r)
                self.revealed.append(int(idx[j]))
            out["examples"] = rows
        if req.get("activations"):
            out["activations"] = _act_summary(acts)
        self.used += 1
        self.log.append({"req": req, "acc": out["accuracy"], "n": out["n"]})
        return out


def _ce(logits, y):
    z = logits - logits.max(-1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(-1, keepdims=True))
    return -lp[np.arange(len(y)), y].mean()


def _act_summary(acts: dict) -> dict:
    s = {}
    for k, a in acts.items():
        if k == "attn_pattern":  # B,H,T -> mean attention from last position per head
            s[k + "_mean_from_last"] = np.round(a.mean(0), 3).tolist()
        elif k == "head_out":
            s[k + "_norm_mean"] = np.round(np.linalg.norm(a, axis=-1).mean(0), 3).tolist()
        else:
            s[k] = {"mean": np.round(a.mean(0), 3).tolist(),
                    "frac_active": np.round((a > 0).mean(0), 2).tolist()}
    return s


def fmt(d: dict) -> str:
    return json.dumps(d, separators=(",", ":"))
