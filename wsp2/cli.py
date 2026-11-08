"""wsp2 command line.

  python -m wsp2 hwprobe
  python -m wsp2 bank     --config configs/pilot.yaml               # list + materialise episodes
  python -m wsp2 run      --config configs/pilot.yaml --editors configs/editors.yaml [--only NAME ...]
  python -m wsp2 report   --results results/pilot
  python -m wsp2 freeze   --prereg PREREG.md                         # print the hash that seeds the test pool
  python -m wsp2 power    --results results/pilot --delta 0.1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from . import hwprobe
from .bank import check_manifest, file_sha256, materialize, plan_bank, write_manifest
from .episode import Arm
from .report import build
from .runner import collect, run_matrix


def _load(p):
    return yaml.safe_load(Path(p).read_text())


def _specs(cfg):
    prereg = None
    if cfg["pool"] == "test":
        pr = Path(cfg["prereg"])
        prereg = file_sha256(pr)
        want = cfg.get("prereg_sha256")
        if want and want != prereg:
            sys.exit(f"PREREG hash mismatch: config pins {want}, file is {prereg}. Refusing to run test pool.")
    specs = plan_bank(cfg["bank"], cfg["pool"], prereg)
    if cfg.get("episodes"):  # explicit subset, e.g. a validation slice
        keep = set(cfg["episodes"])
        specs = [s for s in specs if s.id in keep]
    return specs


def main(argv=None):
    ap = argparse.ArgumentParser(prog="wsp2")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("hwprobe")
    b = sub.add_parser("bank"); b.add_argument("--config", required=True)
    b.add_argument("--manifest", help="write a content-hash manifest of the admitted bank to this path")
    r = sub.add_parser("run"); r.add_argument("--config", required=True); r.add_argument("--editors", required=True)
    r.add_argument("--only", nargs="*"); r.add_argument("--limit", type=int)
    r.add_argument("--arms", nargs="*")
    rp = sub.add_parser("report"); rp.add_argument("--results", required=True); rp.add_argument("--title", default=None)
    f = sub.add_parser("freeze"); f.add_argument("--prereg", default="PREREG.md")
    pw = sub.add_parser("power"); pw.add_argument("--results", required=True); pw.add_argument("--delta", type=float, default=0.1)
    pw.add_argument("--arm", default=None)
    pw.add_argument("--key", default="S", help="S or repair")
    pw.add_argument("--n-compare", type=int, default=14,
                    help="size of the confirmatory Holm family (default: 7 contenders x 2 baselines)")
    a = ap.parse_args(argv)

    if a.cmd == "hwprobe":
        hwprobe.main()
    elif a.cmd == "bank":
        cfg = _load(a.config)
        specs = _specs(cfg)
        ok = 0
        for s in specs:
            e = materialize(s, cfg.get("cache", "cache"), cfg["bank"].get("min_gap", 0.25))
            ok += e is not None
            print(f"{s.id:60s} {'gap=%.3f' % e['meta']['practice_gap'] if e else 'SKIPPED'}")
        print(f"{ok}/{len(specs)} episodes admitted")
        if a.manifest:
            adm = [s for s in specs if materialize(s, cfg.get("cache", "cache")) is not None]
            write_manifest(adm, cfg.get("cache", "cache"), a.manifest)
            print("manifest:", json.loads(Path(a.manifest).read_text())["bank_sha256"], "->", a.manifest)
    elif a.cmd == "run":
        cfg, eds = _load(a.config), _load(a.editors)["editors"]
        if a.only:
            eds = {k: v for k, v in eds.items() if k in a.only}
        specs = [s for s in _specs(cfg) if materialize(s, cfg.get("cache", "cache")) is not None]
        if cfg.get("bank_manifest"):
            check_manifest(specs, cfg.get("cache", "cache"), cfg["bank_manifest"])
        elif cfg["pool"] == "test":
            sys.exit("test pool requires bank_manifest in the config (python -m wsp2 bank --manifest ...)")
        if a.limit:
            specs = specs[: a.limit]
        arms = [Arm.from_dict(x) for x in cfg["arms"]]
        if a.arms:
            arms = [x for x in arms if x.name in a.arms]
        out = cfg["results"]
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "run_config.json").write_text(json.dumps({"config": cfg, "editors": list(eds)}, indent=1))
        recs = run_matrix(specs, arms, eds, out, cfg.get("cache", "cache"), cfg.get("reps", 1), cfg.get("workers", 4))
        print(f"{len(recs)} cells done -> {out}")
        print(build(collect(out), Path(out) / "report", cfg.get("title", "wsp_bench v2")))
    elif a.cmd == "report":
        print(build(collect(a.results), Path(a.results) / "report", a.title or f"wsp_bench v2: {a.results}"))
    elif a.cmd == "freeze":
        h = file_sha256(a.prereg)
        print(f"sha256({a.prereg}) = {h}\nPut this in configs/final.yaml as prereg_sha256 and commit both "
              f"files before generating test seeds.")
    elif a.cmd == "power":
        from collections import defaultdict
        import numpy as np
        from .stats import episodes_needed
        recs = [r for r in collect(a.results) if r.get("category") == "llm" and (not a.arm or r["arm"] == a.arm)]
        by = defaultdict(dict)
        for r in recs:
            by[r["editor"]][(r["episode"], r.get("rep", 0))] = float(r[a.key])
        eds = sorted(by)
        sds = []
        for i, x in enumerate(eds):
            for y in eds[i + 1:]:
                ks = set(by[x]) & set(by[y])
                if len(ks) >= 3:
                    sds.append(np.std([by[x][k] - by[y][k] for k in ks], ddof=1))
        if not sds:
            # fall back to between-episode SD of single editor
            allS = [float(r[a.key]) for r in recs]
            sds = [np.std(allS, ddof=1) * np.sqrt(2)] if len(allS) > 2 else [0.5]
            print("not enough paired LLM data; using single-editor SD x sqrt(2) as a placeholder")
        sd = float(np.median(sds))
        print(f"median paired SD of {a.key} = {sd:.3f}  (Holm family size {a.n_compare})")
        for d in (0.05, 0.1, 0.15, 0.2, 0.3):
            print(f"  delta={d:.2f}: {episodes_needed(sd, d, n_compare=a.n_compare)} episodes per editor per arm")


if __name__ == "__main__":
    main()
