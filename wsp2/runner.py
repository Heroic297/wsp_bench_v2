"""Run editors x arms x episodes.  Resumable: a finished cell has score.json and is skipped."""
from __future__ import annotations

import json
import zlib
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import kernel
from .bank import EpisodeSpec, materialize
from .editors import llm
from .editors.scripted import SCRIPTED, Ctx
from .episode import Arm, Episode
from .probes import ProbeTool
from .scoring import score
from .targets import get_target


def cell_dir(out_root, editor, arm, eid):
    return Path(out_root) / editor / arm / eid


def probe_seed(eid: str, arm: str) -> int:
    """Probe sampling depends on episode and arm only, so editors see identical draws."""
    import zlib
    return zlib.crc32(f"{eid}|{arm}".encode())


def run_scripted(editor: str, spec: EpisodeSpec, arm: Arm, out_root, cache="cache", rep=0) -> dict:
    d = cell_dir(out_root, editor, arm.name, spec.id) / f"rep{rep}"
    if (d / "score.json").exists():
        return json.loads((d / "score.json").read_text())
    ep = materialize(spec, cache)
    if ep is None:
        return {"episode": spec.id, "skipped": True}
    t = get_target(spec.target, spec.clean_seed, Path(cache) / "targets")
    cat, fn = SCRIPTED[editor]
    pt = ProbeTool(t, ep["w_fault"], arm.probes, seed=probe_seed(spec.id, arm.name) + rep)
    rng = np.random.default_rng([probe_seed(spec.id, arm.name), rep, len(editor)])
    t0 = time.time()
    w = fn(Ctx(t, ep["w_fault"], pt, rng), probes=arm.probes)
    sc = score(t, ep["w_fault"], w, ep["truth"], None)
    rec = {"editor": editor, "category": cat, "episode": spec.id, "target": spec.target,
           "clean_seed": spec.clean_seed, "families": spec.families, "arm": arm.name,
           "probes_budget": arm.probes, "probes_used": pt.used, "interface": "scripted",
           "rep": rep, "wall_s": round(time.time() - t0, 2), **sc}
    d.mkdir(parents=True, exist_ok=True)
    (d / "score.json").write_text(json.dumps(rec, indent=1, default=float))
    return rec


def run_llm(editor: str, editor_cfg: dict, spec: EpisodeSpec, arm: Arm, out_root, cache="cache",
            rep=0, log=print) -> dict:
    d = cell_dir(out_root, editor, arm.name, spec.id) / f"rep{rep}"
    if (d / "score.json").exists():
        return json.loads((d / "score.json").read_text())
    ep_data = materialize(spec, cache)
    if ep_data is None:
        return {"episode": spec.id, "skipped": True}
    t = get_target(spec.target, spec.clean_seed, Path(cache) / "targets")
    cfg = dict(editor_cfg)
    # restart cleanly if a previous attempt crashed mid-episode
    if d.exists():
        import shutil
        shutil.rmtree(d)
    if cfg.get("kind") == "relay":
        cfg["dir"] = str(d / "relay")
    ed = llm.make(cfg)
    ep = Episode(t, ep_data["w_fault"], ep_data["truth"], spec.id, arm, d,
                 probe_seed=probe_seed(spec.id, arm.name) + rep)
    msg = ep.start()
    errors = 0
    while msg is not None:
        try:
            reply, usage = ed.respond(ep.messages)
        except Exception as e:  # provider failure: record, retry turn up to 2 times
            errors += 1
            (d / "errors.log").open("a").write(f"{time.ctime()} {e!r}\n")
            if errors > 2:
                ep.state.done, ep.state.end_reason = True, f"provider error: {e!r}"[:300]
                break
            time.sleep(10)
            continue
        msg = ep.step(reply, usage)
        log(f"  [{editor}/{arm.name}/{spec.id}] {ep._status()}")
    rec = ep.finish({"editor": editor, "category": "llm", "target": spec.target,
                     "clean_seed": spec.clean_seed, "rep": rep,
                     "model": editor_cfg.get("model", editor_cfg.get("cmd", "relay"))})
    return rec


def _subset(specs, arm):
    """Outcome-blind subset: order by crc32(episode id) and keep the first ``arm.subset``."""
    if not getattr(arm, "subset", 0):
        return specs
    return sorted(specs, key=lambda s: zlib.crc32(s.id.encode()))[: arm.subset]


def run_matrix(specs, arms, editors: dict, out_root, cache="cache", reps=1, workers=4, log=print):
    """editors: name -> {"kind": "scripted"} or an llm config.  Returns list of records."""
    recs, jobs = [], []
    scripted = [(n, c) for n, c in editors.items() if c.get("kind") == "scripted"]
    llms = [(n, c) for n, c in editors.items() if c.get("kind") != "scripted"]
    for s in specs:  # warm caches serially (targets + faults) to avoid races
        materialize(s, cache)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for n, _ in scripted:
            for a in arms:
                for s in specs:
                    for r in range(reps):
                        jobs.append(ex.submit(run_scripted, n, s, a, out_root, cache, r))
        for f in as_completed(jobs):
            recs.append(f.result())
    for n, c in llms:
        par = int(c.get("parallel", 1))
        cfg = {k: v for k, v in c.items() if k not in ("parallel", "arms")}
        use_arms = [a for a in arms if not c.get("arms") or a.name in c["arms"]]
        cells = [(s, a, r) for a in use_arms for s in _subset(specs, a) for r in range(reps)]
        with ThreadPoolExecutor(max_workers=par) as ex:
            futs = {ex.submit(run_llm, n, cfg, s, a, out_root, cache, r, log): (s, a) for s, a, r in cells}
            for f in as_completed(futs):
                try:
                    recs.append(f.result())
                except Exception:
                    s, a = futs[f]
                    log(f"FAILED {n}/{a.name}/{s.id}\n{traceback.format_exc()}")
    return recs


def collect(out_root) -> list[dict]:
    from .scoring import derive
    recs = [derive(json.loads(p.read_text())) for p in sorted(Path(out_root).rglob("score.json"))]
    if not recs and (Path(out_root) / "report" / "records.jsonl").exists():
        # pushed results branches carry only the report; fall back to its records
        recs = [derive(json.loads(l)) for l in (Path(out_root) / "report" / "records.jsonl").read_text().splitlines() if l]
    return recs
