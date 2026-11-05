"""v1-style closed JSON patch DSL, kept as an *interface ablation* arm.

Reply with  ```ops [ {...}, {...} ]```  -- a list of at most 8 operations per turn.
Read ops:   list_params | read {name, rows?, cols?} | param_stats {name}
            | svd {name, k?} (top-k singular values only)
Mutations:  set_entries {name, index:[[i,j],...], values:[...]} | set_row {name, row, values}
            | scale {name, rows?|cols?, factor} | add_rank1 {name, u, v, alpha}
            | project_out {name, vector, side:"left"|"right"} | prune {name, index:[[i,j],...]}
            | reset {name}
Indices refer to the 2-D view of a tensor (3-D tensors are viewed as [H*d_in, d_out]).
"""
from __future__ import annotations

import json

import numpy as np

MAX_OPS = 8


def _view(a):
    return a.reshape(-1, a.shape[-1]) if a.ndim == 3 else a


def apply_ops(ops, w: dict, w_orig: dict) -> tuple[str, int]:
    if not isinstance(ops, list):
        return "error: ops must be a JSON list", 0
    lines, n_mut = [], 0
    for op in ops[:MAX_OPS]:
        try:
            kind = op.get("op")
            name = op.get("name")
            if kind == "list_params":
                lines.append(json.dumps({k: list(v.shape) for k, v in w.items()}))
                continue
            if name not in w:
                lines.append(f"error: unknown tensor {name}")
                continue
            a = w[name]
            V = _view(a) if a.ndim > 1 else a
            if kind == "read":
                sub = V
                if a.ndim > 1:
                    rows = op.get("rows"); cols = op.get("cols")
                    sub = V[rows] if rows is not None else V
                    sub = sub[:, cols] if cols is not None else sub
                    if sub.size > 4000:
                        sub = sub[:40, :100]
                lines.append(f"{name}{list(np.shape(sub))}: " + np.array2string(np.asarray(sub), precision=3,
                                                                               threshold=4001, max_line_width=160))
            elif kind == "param_stats":
                st = {"shape": list(a.shape), "mean": float(a.mean()), "std": float(a.std()),
                      "min": float(a.min()), "max": float(a.max())}
                if a.ndim > 1:
                    st["row_norms"] = np.round(np.linalg.norm(V, axis=1), 3).tolist()[:200]
                    st["col_norms"] = np.round(np.linalg.norm(V, axis=0), 3).tolist()[:200]
                lines.append(f"{name}: " + json.dumps(st))
            elif kind == "svd":
                s = np.linalg.svd(V, compute_uv=False)[: int(op.get("k", 10))]
                lines.append(f"{name} top singular values: {np.round(s, 4).tolist()}")
            else:
                V = V.copy()
                if kind == "set_entries":
                    for (i, j), val in zip(op["index"], op["values"]):
                        V[i, j] = val
                elif kind == "set_row":
                    V[int(op["row"])] = np.asarray(op["values"], np.float32)
                elif kind == "scale":
                    f = float(op["factor"])
                    if "rows" in op:
                        V[op["rows"]] *= f
                    elif "cols" in op:
                        V[:, op["cols"]] *= f
                    else:
                        V *= f
                elif kind == "add_rank1":
                    V += float(op.get("alpha", 1.0)) * np.outer(op["u"], op["v"]).astype(np.float32)
                elif kind == "project_out":
                    vec = np.asarray(op["vector"], np.float64)
                    vec /= np.linalg.norm(vec) + 1e-12
                    if op.get("side", "left") == "left":
                        V = (V - np.outer(vec, vec @ V)).astype(np.float32)
                    else:
                        V = (V - np.outer(V @ vec, vec)).astype(np.float32)
                elif kind == "prune":
                    for i, j in op["index"]:
                        V[i, j] = 0
                elif kind == "reset":
                    V = _view(w_orig[name]).copy() if a.ndim > 1 else w_orig[name].copy()
                else:
                    lines.append(f"error: unknown op {kind}")
                    continue
                if not np.isfinite(V).all():
                    lines.append(f"error: {kind} produced non-finite values; not applied")
                    continue
                w[name] = np.asarray(V, np.float32).reshape(a.shape)
                n_mut += 1
                lines.append(f"ok: {kind} {name}")
        except Exception as e:  # noqa: BLE001
            lines.append(f"error in {op}: {type(e).__name__}: {e}")
    if len(ops) > MAX_OPS:
        lines.append(f"note: only the first {MAX_OPS} ops were run")
    return "\n".join(lines), n_mut
