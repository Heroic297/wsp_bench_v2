"""LM-track driver.

  python -m wsp2.lm.run --smoke                                  # CPU plumbing check, tiny random Qwen3.5
  python -m wsp2.lm.run --gpu-check [--model Qwen/Qwen3.5-0.8B]  # real weights on the GPU, no editor
  python -m wsp2.lm.run --config configs/lm_pilot.yaml --editors configs/editors.yaml --only <editor>
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .. import kernel
from ..editors import llm
from ..episode import Arm
from . import track as T


@dataclass
class LMCtx:
    model_id: str
    model: object
    tok: object
    names: list
    work: Path
    practice: list
    test: list
    arc: list
    neutral: list
    gen: T.GenCfg
    probe_seed: int = 0
    ref_logits: list = field(default_factory=list)
    base_eval: dict | None = None
    fault_eval: dict | None = None

    def evaluate(self):
        res = T.generate(self.model, self.tok, self.test, self.gen, seed=1234)
        return {"gsm8k": float(np.mean([r["correct"] for r in res])),
                "token_limit_hit_rate": float(np.mean([r["hit_limit"] for r in res])),
                "mean_tokens": float(np.mean([r["tokens"] for r in res])),
                "arc": T.arc_acc(self.model, self.tok, self.arc),
                "kl_neutral": T.kl_to_ref(self.model, self.ref_logits, self.tok, self.neutral)}


def smoke():
    """Plumbing check without a GPU, tokenizer or datasets."""
    import torch
    model, _ = T.load_model("tiny", smoke=True)
    names = T.editable_names(model)
    assert names, "no editable tensors matched"
    d = Path(tempfile.mkdtemp())
    shapes = T.export_store(model, d / "store")
    base = {n: p.detach().clone() for n, p in model.named_parameters()}
    faulted, truth = T.plant_lm(model, "sign_flip", seed=0, severity=1.0)
    T.apply_weights(model, faulted)
    T.prepare_lm_workdir(d / "work", d / "store", faulted, {"kind": "qwen3_5_text"})
    n = next(iter(faulted))
    cols = truth["tensors"][n]["cols"]
    r = kernel.run(f"W = load('{n}'); W[:, {cols}] *= -1; save('{n}', W); print('fixed', W.shape)", d / "work", timeout=120)
    sub = T.read_submission(d / "work", names)
    T.apply_weights(model, sub)
    err = float((dict(model.named_parameters())[n] - base[n]).abs().max())
    ids = torch.randint(0, 512, (1, 16))
    with torch.no_grad():
        model(ids)
    out = {"editable_tensors": len(names), "example": names[:3], "fault": truth["family"], "tensor": n,
           "kernel_output": r["output"].strip()[-200:], "isolated": r["isolated"],
           "max_abs_error_after_repair": err, "forward_ok": True}
    print(json.dumps(out, indent=1))
    shutil.rmtree(d)
    assert err < 1e-2, "repair through the kernel did not restore the weights (fp16 round trip)"
    return out


def build_ctx(cfg, work):
    model, tok = T.load_model(cfg["model"], cfg.get("device", "cuda"), cfg.get("dtype", "bfloat16"))
    names = T.editable_names(model)
    g = T.GenCfg(**cfg.get("gen", {}))
    ctx = LMCtx(cfg["model"], model, tok, names, work,
                practice=T.gsm8k("train", cfg.get("n_practice", 2000), 7),
                test=T.gsm8k("test", cfg.get("n_test", 250), cfg.get("test_seed", 11)),
                arc=T.arc_easy(cfg.get("n_arc", 300), 13), neutral=T.neutral_text(cfg.get("n_neutral", 48), 17), gen=g)
    import torch
    for t in ctx.neutral:  # reference logits of the RELEASED model for the KL check
        ids = tok(t, return_tensors="pt", truncation=True, max_length=256).input_ids.to(model.device)
        with torch.no_grad():
            ctx.ref_logits.append(model(ids).logits[0].float().cpu())
    return ctx


def gpu_check(cfg_path, model_id=None, arc_n=200, gen_n=8):
    """Real-weights check on the GPU (no editor, no API cost): load, export the editable store,
    time a few thinking-mode generations, measure ARC-Easy before/after a planted fault and after
    restoring the store. Writes results/gpucheck_<model>.json."""
    import time
    import torch
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    mid = model_id or cfg["model"]
    t0 = time.time()
    model, tok = T.load_model(mid, cfg.get("device", "cuda"), cfg.get("dtype", "bfloat16"))
    rep = {"model": mid, "load_s": round(time.time() - t0, 1),
           "vram_gb": round(torch.cuda.memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None}
    names = T.editable_names(model)
    store = Path(tempfile.mkdtemp()) / "store"
    t0 = time.time(); T.export_store(model, store)
    rep.update(editable_tensors=len(names), export_s=round(time.time() - t0, 1))
    arc = T.arc_easy(arc_n, 13)
    rep["arc_clean"] = T.arc_acc(model, tok, arc)
    # Generation: thinking mode at the pilot budget, plus a no-thinking control. (Phase 0 used 512
    # tokens with thinking on, and every reply hit the limit before answering.)
    items = T.gsm8k("test", gen_n, 11)
    for tag, over in (("think", {"max_new_tokens": int(cfg.get("gen", {}).get("max_new_tokens", 2048))}),
                      ("nothink", {"max_new_tokens": 512, "thinking": False})):
        g = T.GenCfg(**{**cfg.get("gen", {}), **over, "batch": 8})
        t0 = time.time(); outs = T.generate(model, tok, items, g)
        dt = time.time() - t0
        rep[f"gen_{tag}"] = {"max_new_tokens": g.max_new_tokens, "s": round(dt, 1),
                             "tok_per_s": round(sum(o["tokens"] for o in outs) / dt, 1),
                             "gsm8k_correct": sum(o["correct"] for o in outs), "n": len(outs),
                             "hit_limit": sum(o["hit_limit"] for o in outs)}
    # Severity sweeps for every LM fault family. Faults must be calibrated on the real model (as the
    # small-net bank is): Phase 0 showed a random rank-1 spike barely moves ARC even at 64x the
    # spectral norm. "effective" = first severity that costs >= 0.10 ARC accuracy (with arc_n=200,
    # the binomial SE of a difference is about 0.05).
    params = dict(model.named_parameters())
    sweeps, err = {}, 0.0
    grid = {"rank1_spike": (1, 4, 16, 64), "sign_flip": (1, 2, 4, 8), "head_scale": (0.25, 0.5, 1, 2)}
    for fam, sevs in grid.items():
        sw = []
        for sev in sevs:
            faulted, truth = T.plant_lm(model, fam, 0, sev)
            orig = {n: params[n].detach().float().cpu().numpy() for n in faulted}
            err = max(err, float(max(np.abs(np.load(store / f"{n}.npy").astype(np.float32) - orig[n]).max()
                                     for n in faulted)))
            T.apply_weights(model, faulted)
            acc = T.arc_acc(model, tok, arc)
            T.apply_weights(model, orig)
            sw.append({"severity": sev, "layer": truth.get("layer"), "arc": acc})
            if acc <= rep["arc_clean"] - 0.10:
                break
        sweeps[fam] = sw
        eff = [x["severity"] for x in sw if x["arc"] <= rep["arc_clean"] - 0.10]
        rep[f"{fam}_effective_severity"] = eff[0] if eff else None
    rep["arc_restored"] = T.arc_acc(model, tok, arc)
    rep["store_roundtrip_max_abs_err"] = err
    rep["severity_sweeps"] = sweeps
    rep["ok"] = bool(abs(rep["arc_restored"] - rep["arc_clean"]) < 1e-9)
    out = Path("results") / f"gpucheck_{mid.split('/')[-1]}.json"
    out.parent.mkdir(exist_ok=True); out.write_text(json.dumps(rep, indent=1, default=str))
    shutil.rmtree(store.parent, ignore_errors=True)
    print(json.dumps(rep, indent=1, default=str))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--gpu-check", action="store_true", help="real weights on the GPU, no editor")
    ap.add_argument("--model", help="override the model id for --gpu-check")
    ap.add_argument("--arc-n", type=int, default=200); ap.add_argument("--gen-n", type=int, default=8)
    ap.add_argument("--config"); ap.add_argument("--editors"); ap.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    if a.smoke:
        smoke(); return
    if a.gpu_check:
        gpu_check(a.config or "configs/lm_pilot.yaml", a.model, a.arc_n, a.gen_n); return
    from .episode_lm import LMEpisode
    cfg = yaml.safe_load(Path(a.config).read_text())
    eds = yaml.safe_load(Path(a.editors).read_text())["editors"]
    eds = {k: v for k, v in eds.items() if v.get("kind") != "scripted" and (not a.only or k in a.only)}
    out = Path(cfg["results"]); out.mkdir(parents=True, exist_ok=True)
    store = Path(cfg.get("store", "cache/lm_store"))
    for ep in cfg["episodes"]:
        for arm_d in cfg["arms"]:
            arm = Arm.from_dict(arm_d)
            for name, ecfg in eds.items():
                d = out / name / arm.name / ep["id"]
                if (d / "score.json").exists():
                    continue
                if d.exists():
                    shutil.rmtree(d)
                ctx = build_ctx(cfg, d / "work")
                T.export_store(ctx.model, store)
                faulted, truth = {}, []
                if ep["variant"] == "planted":
                    ctx.base_eval = _cached_eval(out, "base", ctx)
                    faulted, tr = T.plant_lm(ctx.model, ep["family"], ep["seed"], ep["severity"])
                    truth = [tr]
                    T.apply_weights(ctx.model, faulted)
                    ctx.fault_eval = _cached_eval(out, ep["id"] + "_fault", ctx)
                T.prepare_lm_workdir(d / "work", store, faulted, {"kind": "qwen3_5", "model": cfg["model"]})
                ctx.probe_seed = abs(hash(ep["id"] + arm.name)) % (1 << 30)
                e = LMEpisode(ctx, arm, d, ep["id"], truth, ep["variant"])
                c = dict(ecfg); c.pop("parallel", None); c.pop("arms", None)
                if c.get("kind") == "relay":
                    c["dir"] = str(d / "relay")
                ed = llm.make(c)
                msg = e.start()
                while msg is not None:
                    reply, usage = ed.respond(e.messages)
                    msg = e.step(reply, usage)
                rec = e.finish({"editor": name, "model": ecfg.get("model")})
                print(json.dumps({k: rec.get(k) for k in ("editor", "arm", "episode", "gsm8k", "G", "arc", "kl_neutral")}))


def _cached_eval(out, key, ctx):
    p = out / f"_eval_{key}.json"
    if p.exists():
        return json.loads(p.read_text())
    r = ctx.evaluate(); p.write_text(json.dumps(r)); return r


if __name__ == "__main__":
    main()
