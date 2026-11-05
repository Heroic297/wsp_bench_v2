import json
import os

import numpy as np
import pytest

from wsp2 import kernel
from wsp2.bank import EpisodeSpec, materialize, plan_bank, seeds_for_pool
from wsp2.episode import Arm, Episode
from wsp2.scoring import score
from wsp2.targets import get_target

CACHE = os.environ.get("WSP2_TEST_CACHE", "cache")


@pytest.fixture(scope="module")
def ep():
    spec = EpisodeSpec("dev-digits_mlp-s0-sign_flip-f1", "dev", "digits_mlp", 0, ["sign_flip"], 1)
    e = materialize(spec, CACHE)
    t = get_target("digits_mlp", 0, f"{CACHE}/targets")
    return spec, e, t


def test_bank_pools_disjoint():
    dev = set(seeds_for_pool("dev", 10))
    test = set(seeds_for_pool("test", 10, "ab" * 32))
    assert not dev & test and min(test) >= 1000
    assert seeds_for_pool("test", 10, "ab" * 32) == seeds_for_pool("test", 10, "ab" * 32)
    with pytest.raises(ValueError):
        seeds_for_pool("test", 3, None)


def test_plan_is_deterministic():
    cfg = {"targets": ["digits_mlp"], "clean_seeds": 2, "singles_per_family": 1, "compounds": 2}
    assert [s.id for s in plan_bank(cfg, "dev")] == [s.id for s in plan_bank(cfg, "dev")]


def test_gap_and_oracle(ep):
    spec, e, t = ep
    assert e["meta"]["practice_gap"] >= 0.25
    s = score(t, e["w_fault"], t.weights, e["truth"], None)
    assert s["G"] > 0.95 and s["D"] < 0.05
    s0 = score(t, e["w_fault"], e["w_fault"], e["truth"], None)
    assert s0["G"] == 0 and s0["D"] == 0 and s0["l0"] == 0


def test_localisation_perfect(ep):
    spec, e, t = ep
    tr = e["truth"][0]
    diag = {"fault_types": ["sign_flip"], "tensors": list(tr["tensors"]),
            "units": [[tr["layer"], u] for u in tr["units"]]}
    s = score(t, e["w_fault"], e["w_fault"], e["truth"], diag)
    assert s["loc_tensor_f1"] == 1.0 and s["loc_unit_f1"] == 1.0 and s["family_correct"]


def test_kernel_save_and_guards(tmp_path, ep):
    spec, e, t = ep
    kernel.prepare_workdir(tmp_path, e["w_fault"], t.arch)
    r = kernel.run("W = load('out.W'); save('out.W', W * 1.0); print(saved(), SHAPES['out.W'])", tmp_path)
    assert "out.W" in r["output"], r
    sub = kernel.load_submission(tmp_path, e["w_fault"])
    assert np.allclose(sub["out.W"], e["w_fault"]["out.W"])
    r = kernel.run("import torch", tmp_path)
    assert "not available" in r["output"] or "Error" in r["output"]
    r = kernel.run("open('/etc/passwd').read()", tmp_path)
    assert "Error" in r["output"] or "denied" in r["output"].lower()
    r = kernel.run("import socket", tmp_path)
    assert "Error" in r["output"]
    assert "backprop" in kernel.audit("loss.backward()") or kernel.audit("loss.backward()")


def test_episode_protocol(tmp_path, ep):
    spec, e, t = ep
    arm = Arm(name="k2", probes=2, max_turns=5)
    E = Episode(t, e["w_fault"], e["truth"], spec.id, arm, tmp_path)
    first = E.start()
    assert "No training" in first and "2 passes" in first
    tr = e["truth"][0]
    rows = tr["tensors"][next(iter(tr["tensors"]))]["rows"]
    name = next(iter(tr["tensors"]))
    fix = f"W = load('{name}'); W[{rows}] *= -1; save('{name}', W); print('ok')"
    m = E.step("Flip back.\n```python\n" + fix + "\n```")
    assert "ok" in m and "kernel runs 1/" in m
    m = E.step('```probe\n{"n": 64, "compare": true}\n```')
    assert '"accuracy"' in m
    m = E.step("no block here")
    assert "No action block" in m
    m = E.step('```submit\n{"fault_types":["sign_flip"],"tensors":["%s"],"units":[]}\n```' % name)
    assert m is None
    rec = E.finish()
    assert rec["G"] > 0.95 and rec["family_correct"] and rec["probes_used"] == 1
    assert json.loads((tmp_path / "score.json").read_text())["episode"] == spec.id


def test_zero_probe_arm_refuses(tmp_path, ep):
    spec, e, t = ep
    E = Episode(t, e["w_fault"], e["truth"], spec.id, Arm(name="k0", probes=0, max_turns=3), tmp_path)
    E.start()
    m = E.step('```probe\n{}\n```')
    assert "No forward passes" in m
