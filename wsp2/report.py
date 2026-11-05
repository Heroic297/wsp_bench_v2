"""Markdown report + charts from a results folder."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .stats import episodes_needed, holm, paired, rank_probabilities, summarize

REF_CATS = ("reference", "gradient")


def _fmt(s):
    return f"{s['mean']:.3f} [{s['lo']:.3f}, {s['hi']:.3f}]"


def _group(recs, *keys):
    g = defaultdict(list)
    for r in recs:
        g[tuple(r.get(k) for k in keys)].append(r)
    return g


def _fam(r):
    return "+".join(r["families"])


def build(recs, out_dir, title="wsp_bench v2 report", n_boot=4000):
    recs = [r for r in recs if not r.get("skipped") and "S" in r]
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    L = [f"# {title}", "", f"Episodes scored: {len(recs)}  ", 
         f"Distinct episodes: {len({r['episode'] for r in recs})}  ",
         f"Clean-model clusters: {len({(r['target'], r['clean_seed']) for r in recs})}", ""]

    # ---------------------------------------------------------------- main table
    L += ["## Editor x arm", "",
          "S = G - D (95% two-stage cluster bootstrap). G = normalised hidden-set recovery, "
          "D = hidden regressions on examples the faulted net got right. repair = share of episodes with "
          "G >= 0.5 and D <= 0.05; harm = share with S < -0.05 (worse than returning the damaged net).", "",
          "| editor | cat | arm | n | S | repair | harm | G | D | hard pass | D_ood | tensor F1 | family ok | probes | L0 frac | tokens out |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for (ed, arm), rr in sorted(_group(recs, "editor", "arm").items()):
        S = summarize(rr, "S", n_boot)
        diag = [r for r in rr if r.get("diagnosis_given")]
        rows.append((ed, arm, S["mean"]))
        L.append("| " + " | ".join([
            ed, rr[0].get("category", ""), arm, str(len(rr)), _fmt(S),
            f"{np.mean([r['repair'] for r in rr]):.2f}", f"{np.mean([r['harm'] for r in rr]):.2f}",
            f"{np.mean([r['G'] for r in rr]):.3f}", f"{np.mean([r['D'] for r in rr]):.3f}",
            f"{np.mean([r['hard_pass'] for r in rr]):.2f}", f"{np.mean([r['D_ood'] for r in rr]):+.3f}",
            f"{np.mean([r['loc_tensor_f1'] for r in diag]):.2f}" if diag else "-",
            f"{np.mean([r['family_correct'] for r in diag]):.2f}" if diag else "-",
            f"{np.mean([r.get('probes_used', 0) for r in rr]):.1f}",
            f"{np.mean([r['frac_changed'] for r in rr]):.4f}",
            f"{np.mean([r.get('tokens_out', 0) for r in rr]):.0f}" if rr[0].get("category") == "llm" else "-",
        ]) + " |")
    L.append("")

    # ---------------------------------------------------------------- per family
    fams = sorted({_fam(r) for r in recs})
    keys = sorted(_group(recs, "editor", "arm"))
    L += ["## Mean G by fault family", "", "| editor/arm | " + " | ".join(fams) + " |",
          "|---|" + "---|" * len(fams)]
    for ed, arm in keys:
        cells = []
        for f in fams:
            v = [r["G"] for r in recs if r["editor"] == ed and r["arm"] == arm and _fam(r) == f]
            cells.append(f"{np.mean(v):.2f}" if v else "-")
        L.append(f"| {ed}/{arm} | " + " | ".join(cells) + " |")
    L.append("")

    # ---------------------------------------------------------------- calibration flags
    L += ["## Ceiling / floor check (non-reference editors)", ""]
    flags = []
    for f in fams:
        for ed, arm in keys:
            rr = [r for r in recs if r["editor"] == ed and r["arm"] == arm and _fam(r) == f]
            if not rr or rr[0].get("category") in REF_CATS:
                continue
            g = np.mean([r["G"] for r in rr])
            if g > 0.9:
                flags.append(f"- CEILING: {ed}/{arm} on {f} (mean G {g:.2f}, n={len(rr)})")
    for f in fams:
        orc = [r["G"] for r in recs if r["editor"] == "oracle" and _fam(r) == f]
        if orc and np.mean(orc) < 0.9:
            flags.append(f"- FLOOR: oracle mean G {np.mean(orc):.2f} on {f}")
    L += flags or ["- none"]
    L.append("")

    # ---------------------------------------------------------------- paired comparisons
    llm_keys = sorted({(r["editor"], r["arm"]) for r in recs if r.get("category") == "llm"})
    arms = sorted({a for _, a in llm_keys})
    REFS = ("structured_search", "heuristic_suite", "es")
    for key in ("S", "repair"):
        for arm in arms:
            eds = sorted({e for e, a in llm_keys if a == arm})
            sel = lambda e: [r for r in recs if r["editor"] == e and r["arm"] == arm]
            base = {(e, ref): paired(sel(e), sel(ref), key, n_boot) for e in eds for ref in REFS if sel(ref)}
            comps = {(a, b): paired(sel(a), sel(b), key, n_boot) for i, a in enumerate(eds) for b in eds[i + 1:]}
            if not (comps or base):
                continue
            pb, pc = holm({k: v["p"] for k, v in base.items()}), holm({k: v["p"] for k, v in comps.items()})
            L += [f"## Paired differences in {key}, arm {arm}", "",
                  "Editor vs baselines (confirmatory family, Holm within this table), then editor vs editor "
                  "(separate Holm family).", "",
                  f"| A | B | mean({key}_A - {key}_B) | 95% CI | n | p_holm |", "|---|---|---|---|---|---|"]
            for (a, b), v in base.items():
                L.append(f"| {a} | {b} | {v['diff']:+.3f} | [{v['lo']:+.3f}, {v['hi']:+.3f}] | {v['n']} | {pb[(a, b)]:.3f} |")
            for (a, b), v in comps.items():
                L.append(f"| {a} | {b} | {v['diff']:+.3f} | [{v['lo']:+.3f}, {v['hi']:+.3f}] | {v['n']} | {pc[(a, b)]:.3f} |")
            L.append("")
            if key == "S" and len(eds) > 1:
                rp = rank_probabilities({e: sel(e) for e in eds})
                L += ["Rank probabilities (P(rank 1), P(rank 2), ...):", ""]
                L += [f"- {e}: {v}" for e, v in rp.items()] + [""]

    # ---------------------------------------------------------------- within-editor arm contrasts
    contrasts = [("k8", "k0", "value of forward passes"), ("k8", "dsl_k8", "value of the Python kernel"),
                 ("k24", "k8", "value of more forward passes")]
    rowsc = []
    for e in sorted({e for e, _ in llm_keys}):
        for a1, a0, what in contrasts:
            r1 = [r for r in recs if r["editor"] == e and r["arm"] == a1]
            r0 = [r for r in recs if r["editor"] == e and r["arm"] == a0]
            if r1 and r0:
                for key in ("S", "repair"):
                    v = paired(r1, r0, key, n_boot)
                    rowsc.append(f"| {e} | {a1} - {a0} ({what}) | {key} | {v['diff']:+.3f} | "
                                 f"[{v['lo']:+.3f}, {v['hi']:+.3f}] | {v['n']} | {v['p']:.3f} |")
    if rowsc:
        L += ["## Within-editor arm contrasts (reasoning vs tools vs budget)", "",
              "| editor | contrast | outcome | mean diff | 95% CI | n | p (unadjusted) |",
              "|---|---|---|---|---|---|---|", *rowsc, ""]

    # ---------------------------------------------------------------- search-equivalent budget
    for ref in ("structured_search", "es"):
        by_k = defaultdict(list)
        for r in recs:
            if r["editor"] == ref:
                by_k[r["probes_budget"]].append(r["S"])
        if not by_k or not llm_keys:
            continue
        curve = sorted((k, float(np.mean(v))) for k, v in by_k.items())
        L += [f"## Search-equivalent budget ({ref})", "",
              f"Smallest {ref} probe budget whose mean S (all calibration episodes in this results folder) "
              "reaches the editor's mean S. '>' means the search never reached it within the tested budgets. "
              "Indicative only when the editor ran on a subset of episodes.", "",
              "Curve: " + ", ".join(f"k={k}: {v:.3f}" for k, v in curve), "",
              "| editor/arm | mean S | probes used | equivalent probes |", "|---|---|---|---|"]
        for e, a in llm_keys:
            rr = [r for r in recs if r["editor"] == e and r["arm"] == a]
            s_ = float(np.mean([r["S"] for r in rr]))
            eq = next((k for k, v in curve if v >= s_), None)
            L.append(f"| {e}/{a} | {s_:.3f} | {np.mean([r.get('probes_used', 0) for r in rr]):.1f} | "
                     f"{eq if eq is not None else '> ' + str(curve[-1][0])} |")
        L.append("")

    _charts(recs, out)
    L += ["## Charts", "", "![S vs probe budget](budget_curve.png)", "", "![G vs edit size](pareto.png)", ""]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
    (out / "records.jsonl").write_text("\n".join(json.dumps(r, default=str) for r in recs), encoding="utf-8")
    return out / "report.md"


def _charts(recs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for ed, rr in sorted(_group(recs, "editor").items()):
        if ed[0] in ("oracle", "grad_full"):
            continue
        by = defaultdict(list)
        for r in rr:
            if r.get("interface") in ("kernel", "scripted"):
                by[r["probes_budget"]].append(r["S"])
        if not by:
            continue
        ks = sorted(by)
        ax.plot([max(k, 0.5) for k in ks], [np.mean(by[k]) for k in ks], marker="o", label=ed[0])
    ax.set_xscale("log"); ax.set_xlabel("probe budget (k, log; 0 plotted at 0.5)"); ax.set_ylabel("mean S")
    ax.axhline(0, color="#888", lw=0.8); ax.legend(fontsize=7, ncol=2); ax.set_title("Score vs forward-pass budget")
    fig.tight_layout(); fig.savefig(out / "budget_curve.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for ed, rr in sorted(_group(recs, "editor").items()):
        ax.scatter([max(r["frac_changed"], 1e-6) for r in rr], [r["G"] for r in rr], s=12, alpha=0.6, label=ed[0])
    ax.set_xscale("log"); ax.set_xlabel("fraction of parameters changed"); ax.set_ylabel("G")
    ax.legend(fontsize=7, ncol=2); ax.set_title("Recovery vs edit size")
    fig.tight_layout(); fig.savefig(out / "pareto.png", dpi=130); plt.close(fig)
