import json

import numpy as np
import pytest

from wsp2.bank import check_manifest, materialize, plan_bank, write_manifest


def test_manifest_roundtrip_and_tamper(tmp_path):
    cfg = {"targets": ["teacher_mlp"], "clean_seeds": 1, "singles_per_family": 1, "compounds": 0,
           "min_gap": 0.25}
    specs = [s for s in plan_bank(cfg, "dev", None)[:2] if materialize(s, tmp_path) is not None]
    assert specs
    m = tmp_path / "manifest.json"
    write_manifest(specs, tmp_path, m)
    check_manifest(specs, tmp_path, m)                       # identical bank passes
    # rewriting the same arrays (new zip timestamps) must still pass
    f = tmp_path / "episodes" / specs[0].id / "fault.npz"
    z = dict(np.load(f)); np.savez_compressed(f, **z)
    check_manifest(specs, tmp_path, m)
    # a changed weight must fail
    k = next(iter(z)); z[k] = z[k] + 1e-6; np.savez_compressed(f, **z)
    with pytest.raises(SystemExit):
        check_manifest(specs, tmp_path, m)
    assert json.loads(m.read_text())["bank_sha256"]
