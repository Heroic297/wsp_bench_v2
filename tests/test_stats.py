import numpy as np
from wsp2.stats import holm, paired, summarize, episodes_needed


def _recs(ed, shift, n=40, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(0.3, 0.3, n)
    return [{"editor": ed, "episode": f"e{i}", "target": "t", "clean_seed": i % 5,
             "S": float(base[i] + shift + rng.normal(0, 0.05))} for i in range(n)]


def test_paired_detects_shift():
    a, b = _recs("a", 0.2), _recs("b", 0.0)
    r = paired(a, b, n_boot=2000)
    assert 0.15 < r["diff"] < 0.25 and r["lo"] > 0 and r["p"] < 0.01


def test_paired_null():
    a, b = _recs("a", 0.0, seed=0), _recs("b", 0.0, seed=0)
    r = paired(a, b, n_boot=2000)
    assert r["lo"] < 0 < r["hi"] or abs(r["diff"]) < 1e-9


def test_holm_monotone():
    h = holm({"x": 0.01, "y": 0.02, "z": 0.5})
    assert h["x"] == 0.03 and h["y"] == 0.04 and h["z"] == 0.5


def test_summary_and_power():
    s = summarize(_recs("a", 0.0), n_boot=1000)
    assert s["lo"] <= s["mean"] <= s["hi"]
    assert episodes_needed(0.3, 0.1) > episodes_needed(0.3, 0.2)
