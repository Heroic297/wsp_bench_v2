"""Episode bank: many independent, calibrated repair episodes instead of 3 targets x 5 seeds.

An episode is fixed by (target, clean seed, fault families, fault seed).  Pools:
  smoke  v1-style readout scramble, kept only to catch harness regressions
  dev    used for pilots and calibration; anything may be tuned on it
  test   the frozen comparison set; its seeds are derived from the SHA-256 of the
         frozen pre-registration file, so they cannot be chosen after seeing results
"""
from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .faults import MLP_FAMILIES, SMOKE_FAMILIES, TF_FAMILIES, plant
from .targets import get_target


@dataclass
class EpisodeSpec:
    id: str
    pool: str
    target: str
    clean_seed: int
    families: list
    fault_seed: int

    def to_json(self):
        return asdict(self)


def families_for(target: str):
    return TF_FAMILIES if target == "modp_tf" else MLP_FAMILIES


def seeds_for_pool(pool: str, n: int, prereg_hash: str | None = None) -> list[int]:
    if pool in ("dev", "smoke"):
        return list(range(n))
    if pool == "test":
        if not prereg_hash:
            raise ValueError("test seeds require the pre-registration hash (freeze first)")
        base = int(prereg_hash[:8], 16)
        rng = np.random.default_rng(base)
        return sorted(int(s) for s in rng.choice(np.arange(1000, 100_000), n, replace=False))
    raise ValueError(pool)


def plan_bank(cfg: dict, pool: str, prereg_hash: str | None = None) -> list[EpisodeSpec]:
    """cfg keys: targets (list), clean_seeds (int), singles_per_family (int),
    compounds (int per target-seed), smoke_per_target (int)."""
    specs = []
    for target in cfg["targets"]:
        seeds = seeds_for_pool(pool, cfg["clean_seeds"], prereg_hash)
        for cs in seeds:
            if pool == "smoke":
                for j in range(cfg.get("smoke_per_target", 1)):
                    specs.append(_spec(pool, target, cs, SMOKE_FAMILIES, 7000 + j))
                continue
            fams = families_for(target)
            for fam in fams:
                for j in range(cfg.get("singles_per_family", 1)):
                    specs.append(_spec(pool, target, cs, [fam], 100 * cs + j + 1))
            pairs = list(itertools.combinations(fams, 2))
            rng = np.random.default_rng([cs, 99, len(target)])
            for j, k in enumerate(rng.choice(len(pairs), cfg.get("compounds", 0), replace=False)):
                specs.append(_spec(pool, target, cs, list(pairs[k]), 100 * cs + 50 + j))
    return specs


def _spec(pool, target, cs, fams, fs):
    eid = f"{pool}-{target}-s{cs}-{'+'.join(fams)}-f{fs}"
    return EpisodeSpec(eid, pool, target, int(cs), list(fams), int(fs))


def materialize(spec: EpisodeSpec, root: str | Path = "cache", min_gap: float = 0.25):
    """Plant the fault (cached).  Returns dict or None if no severity reaches min_gap."""
    d = Path(root) / "episodes" / spec.id
    if (d / "meta.json").exists():
        meta = json.loads((d / "meta.json").read_text())
        if meta.get("skipped"):
            return None
        z = np.load(d / "fault.npz")
        return {"spec": spec, "w_fault": {k: z[k] for k in z.files},
                "truth": json.loads((d / "truth.json").read_text()), "meta": meta}
    t = get_target(spec.target, spec.clean_seed, Path(root) / "targets")
    d.mkdir(parents=True, exist_ok=True)
    if t.clean_hidden_acc < 0.85:
        (d / "meta.json").write_text(json.dumps({"skipped": "clean model below 0.85 hidden acc"}))
        return None
    res = plant(t, spec.families, spec.fault_seed, min_gap=min_gap)
    if res is None:
        (d / "meta.json").write_text(json.dumps({"skipped": f"no severity reached gap {min_gap}"}))
        return None
    w, truth, gap = res
    np.savez_compressed(d / "fault.npz", **w)
    (d / "truth.json").write_text(json.dumps(truth, indent=1))
    meta = {"practice_gap": gap, "clean_hidden_acc": t.clean_hidden_acc, "spec": spec.to_json()}
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    return {"spec": spec, "w_fault": w, "truth": truth, "meta": meta}


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- frozen bank

def _npz_digest(h, path):
    """Hash array contents, not the zip container (savez timestamps make file bytes unstable)."""
    z = np.load(path, allow_pickle=False)
    for k in sorted(z.files):
        a = z[k]
        h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode())
        h.update(np.ascontiguousarray(a).tobytes())


def episode_digest(spec: EpisodeSpec, root: str | Path = "cache") -> str:
    """Content hash of everything that defines an episode: clean target (weights + data splits),
    planted fault, truth and meta. Clean-target training is not bit-reproducible across CPUs, so
    the bank must be generated once on the execution machine and pinned by these digests."""
    root = Path(root)
    h = hashlib.sha256()
    _npz_digest(h, root / "targets" / f"{spec.target}_s{spec.clean_seed}.npz")
    d = root / "episodes" / spec.id
    _npz_digest(h, d / "fault.npz")
    h.update((d / "truth.json").read_bytes()); h.update((d / "meta.json").read_bytes())
    return h.hexdigest()


def write_manifest(specs, root, path):
    eps = {s.id: episode_digest(s, root) for s in specs}
    body = json.dumps(eps, indent=1, sort_keys=True)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"bank_sha256": hashlib.sha256(body.encode()).hexdigest(),
                                      "episodes": eps}, indent=1, sort_keys=True))
    return path


def check_manifest(specs, root, path):
    """Exit unless every admitted episode matches the pinned manifest exactly."""
    m = json.loads(Path(path).read_text())["episodes"]
    have = {s.id for s in specs}
    bad = sorted(set(m) ^ have)
    bad += [s.id for s in specs if s.id in m and episode_digest(s, root) != m[s.id]]
    if bad:
        raise SystemExit(f"bank does not match manifest {path}: {len(bad)} episodes differ "
                         f"(first: {bad[:3]}). Refusing to run.")
