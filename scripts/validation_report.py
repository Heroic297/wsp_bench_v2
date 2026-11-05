"""Validation report: LLM validation editor + scripted references at every budget, restricted
to the same episodes.  Scripted results come from the calibration run (same code, same probe
seeds), so the search-equivalent budget is computed on identical episodes.

    python scripts/validation_report.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wsp2.report import build  # noqa: E402
from wsp2.runner import collect  # noqa: E402

val = [r for r in collect("results/validation") if r.get("category") == "llm"]
eps = {r["episode"] for r in val}
cal = [r for r in collect("results/calibration") if r["episode"] in eps]
print(build(val + cal, "results/validation/report", "wsp_bench v2 validation (8 dev episodes)"))
