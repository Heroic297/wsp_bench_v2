"""Statistics for paired editor comparisons.

Unit of analysis: an episode.  Episodes that share a clean target model are correlated, so
every interval is a two-stage cluster bootstrap: resample clean-model clusters (target,
clean_seed) with replacement, then episodes within each cluster.  Because every editor runs
the same episodes, editor differences are computed on paired per-episode deltas, which
removes most of the between-episode variance that made v1's intervals overlap.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def _clusters(recs, key="S"):
    by = defaultdict(list)
    for r in recs:
        by[(r["target"], r["clean_seed"])].append(r[key])
    return [np.asarray(v, float) for v in by.values()]


def cluster_boot(values_by_cluster, n_boot=10_000, seed=0):
    rng = np.random.default_rng(seed)
    C = len(values_by_cluster)
    if C == 0:
        return float("nan"), (float("nan"), float("nan"))
    est = float(np.mean(np.concatenate(values_by_cluster)))
    if C == 1:
        v = values_by_cluster[0]
        bs = [rng.choice(v, len(v)).mean() for _ in range(n_boot)]
        return est, tuple(np.percentile(bs, [2.5, 97.5]))
    bs = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(C, size=C)
        s, n = 0.0, 0
        for c in pick:
            v = values_by_cluster[c]
            w = v[rng.integers(len(v), size=len(v))]
            s += w.sum(); n += len(w)
        bs[b] = s / n
    return est, tuple(np.percentile(bs, [2.5, 97.5]))


def summarize(recs, key="S", n_boot=10_000):
    est, (lo, hi) = cluster_boot(_clusters(recs, key), n_boot)
    return {"mean": est, "lo": float(lo), "hi": float(hi), "n": len(recs)}


def paired(recs_a, recs_b, key="S", n_boot=10_000, seed=1):
    """Mean of (a - b) on shared episodes, cluster-bootstrapped, plus a bootstrap p-value."""
    ib = {(r["episode"], r.get("rep", 0)): r for r in recs_b}
    diffs = defaultdict(list)
    for r in recs_a:
        k = (r["episode"], r.get("rep", 0))
        if k in ib:
            diffs[(r["target"], r["clean_seed"])].append(r[key] - ib[k][key])
    cl = [np.asarray(v) for v in diffs.values()]
    if not cl:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "p": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    est = float(np.mean(np.concatenate(cl)))
    bs = np.empty(n_boot)
    C = len(cl)
    for b in range(n_boot):
        pick = rng.integers(C, size=C)
        tot = [cl[c][rng.integers(len(cl[c]), size=len(cl[c]))] for c in pick]
        bs[b] = np.concatenate(tot).mean()
    p = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"diff": est, "lo": float(lo), "hi": float(hi), "p": max(p, 1 / n_boot),
            "n": int(sum(len(c) for c in cl))}


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def rank_probabilities(recs_by_editor: dict, key="S", n_boot=4000, seed=2):
    """P(editor is ranked r) under a joint cluster bootstrap over shared episodes."""
    eds = sorted(recs_by_editor)
    common = set.intersection(*[{(r["episode"], r.get("rep", 0)) for r in recs_by_editor[e]} for e in eds])
    common = sorted(common)
    if not common:
        return {}
    tab = {e: {(r["episode"], r.get("rep", 0)): r for r in recs_by_editor[e]} for e in eds}
    cl = defaultdict(list)
    for k in common:
        r0 = tab[eds[0]][k]
        cl[(r0["target"], r0["clean_seed"])].append([tab[e][k][key] for e in eds])
    cl = [np.asarray(v) for v in cl.values()]
    rng = np.random.default_rng(seed)
    counts = np.zeros((len(eds), len(eds)))
    for _ in range(n_boot):
        pick = rng.integers(len(cl), size=len(cl))
        M = np.concatenate([cl[c][rng.integers(len(cl[c]), size=len(cl[c]))] for c in pick])
        order = np.argsort(-M.mean(0))
        for rank, e in enumerate(order):
            counts[e, rank] += 1
    counts /= n_boot
    return {e: counts[i].round(3).tolist() for i, e in enumerate(eds)}


def episodes_needed(sd_diff: float, delta: float, alpha=0.05, power=0.8, n_compare=21, icc_deff=1.3):
    """Episodes per editor to detect a paired mean difference ``delta`` with Holm/Bonferroni
    alpha/n_compare (conservative), inflated by a design effect for clustering."""
    from scipy.stats import norm
    z = norm.ppf(1 - alpha / (2 * n_compare)) + norm.ppf(power)
    return int(np.ceil(icc_deff * (z * sd_diff / delta) ** 2))
