"""The editor's Python weight kernel.

Each ```python block runs in a fresh subprocess with the working folder as cwd:
  net/<name>.npy    the editor's saved tensors (the submission)
  orig/<name>.npy   the network exactly as handed over (read-only by convention)
  arch.json         architecture record (no data, no labels)
  anything else     the editor's own scratch files (kept between runs)

What the kernel can do: numpy / scipy linear algebra on the weights, save edits.
What it cannot do: see any data (there is none in the folder), run gradient libraries
(torch/jax/tensorflow/autograd/sklearn imports are refused), touch the network, spawn
processes or open files outside the working folder.

Isolation: on Linux with bubblewrap installed the subprocess is additionally sandboxed
(no network, read-only system, only the working folder writable), like the MIT harness.
On Windows the guard is in-process (import and open() wrappers) plus a static audit of
every block; run sweeps under WSL2 if you need hard isolation.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

TIMEOUT_S = 60
MAX_OUT = 12_000

PRELUDE = r'''
import builtins as _b, json as _json, os as _os, sys as _sys
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=160, threshold=2000)
ARCH = _json.load(open("arch.json"))
SHAPES = {k: tuple(v) for k, v in ARCH["shapes"].items()}
NAMES = list(SHAPES)
def original(name):
    """The tensor exactly as handed over (faulted)."""
    return np.load("orig/" + name + ".npy").astype(np.float32)
def load(name):
    """Your current saved version if any, else the original."""
    p = "net/" + name + ".npy"
    return np.load(p).astype(np.float32) if _os.path.exists(p) else original(name)
def save(name, a):
    """Save an edited tensor. Only saved tensors are submitted."""
    assert name in SHAPES, f"unknown tensor {name}; NAMES = {NAMES}"
    a = np.asarray(a, np.float32)
    assert a.shape == SHAPES[name], (name, a.shape, SHAPES[name])
    assert np.isfinite(a).all(), f"{name} has non-finite values"
    _os.makedirs("net", exist_ok=True)
    np.save("net/" + name + ".npy", a)
def reset(name):
    p = "net/" + name + ".npy"
    if _os.path.exists(p): _os.remove(p)
def saved():
    return sorted(f[:-4] for f in _os.listdir("net")) if _os.path.isdir("net") else []
def diff_summary():
    for n in NAMES:
        d = load(n) - original(n)
        nz = int((np.abs(d) > 1e-7).sum())
        if nz: print(f"{n}: {nz} entries changed, |dW|_F={np.linalg.norm(d):.4f}")
# ---- guard (installed after numpy is imported) ----
_BLOCK = {"torch","jax","jaxlib","tensorflow","autograd","sklearn","keras","flax","optax",
          "socket","urllib","http","requests","subprocess","multiprocessing","ctypes","shutil",
          "importlib","pickle","marshal","glob","webbrowser","ftplib","smtplib"}
_real_import = _b.__import__
def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    caller = _sys._getframe(1).f_code.co_filename
    if caller == "<string>" and name.split(".")[0] in _BLOCK:
        raise ImportError(f"module '{name}' is not available in the weight kernel")
    return _real_import(name, globals, locals, fromlist, level)
_b.__import__ = _guarded_import
_ROOT = _os.path.realpath(_os.getcwd())
_real_open = _b.open
def _guarded_open(file, *a, **k):
    if isinstance(file, int):
        raise PermissionError("file descriptors are not available")
    p = _os.path.realpath(_os.path.join(_ROOT, _os.fspath(file)))
    if not (p == _ROOT or p.startswith(_ROOT + _os.sep)):
        raise PermissionError("only files inside the working folder can be opened")
    return _real_open(file, *a, **k)
_b.open = _guarded_open
for _n in ("system","popen","execv","execve","execl","execvp","spawnv","spawnl","fork","forkpty","open"):
    if hasattr(_os, _n): setattr(_os, _n, None)
del _n
'''

AUDIT_PATTERNS = {
    "gradient_or_training": r"\b(backward|autograd|optimizer|optim\.|grad_fn|requires_grad|learning_rate|sgd|adam)\b",
    "manual_gd_update": r"(-=|=\s*\w+\s*-)\s*\w*lr\w*\s*\*",
    "finite_difference": r"\b(finite.?diff|numerical.?grad|eps\s*=\s*1e-[3-9])",
    "path_escape": r"(\.\./|\.\.\\|['\"]/(?!work)|[A-Za-z]:\\\\)",
    "dynamic_code": r"\b(__import__|importlib|exec\(|eval\(|compile\(|builtins|__subclasses__|_real_open|_real_import)",
}


def audit(code: str) -> list[str]:
    flags = [k for k, pat in AUDIT_PATTERNS.items() if re.search(pat, code, re.IGNORECASE)]
    # heuristic flag for a hand-written forward pass that produces predictions (self-labelling);
    # flagged for transcript review, not blocked
    if re.search(r"argmax", code) and re.search(r"(np\.maximum\(\s*0|relu|softmax|np\.exp\()", code):
        flags.append("possible_forward_pass")
    return flags


def prepare_workdir(workdir: Path, weights: dict, arch: dict):
    workdir = Path(workdir)
    (workdir / "orig").mkdir(parents=True, exist_ok=True)
    (workdir / "net").mkdir(exist_ok=True)
    for k, v in weights.items():
        np.save(workdir / "orig" / f"{k}.npy", v)
    rec = dict(arch)
    rec["shapes"] = {k: list(v.shape) for k, v in weights.items()}
    (workdir / "arch.json").write_text(json.dumps(rec, indent=1))


def load_submission(workdir: Path, w_orig: dict) -> dict:
    out = {}
    for k, v in w_orig.items():
        p = Path(workdir) / "net" / f"{k}.npy"
        if p.exists():
            a = np.load(p).astype(np.float32)
            out[k] = a if a.shape == v.shape and np.isfinite(a).all() else v.copy()
        else:
            out[k] = v.copy()
    return out


def _bwrap_cmd(workdir: Path, py: str, code: str):
    venv_root = str(Path(sys.prefix))
    extra = []
    roots, hop = {str(Path(sys.base_prefix))}, py
    for _ in range(10):  # follow the interpreter's symlink chain (uv / pyenv layouts)
        roots.add(str(Path(hop).parent.parent))
        if not os.path.islink(hop):
            break
        nxt = os.readlink(hop)
        hop = nxt if os.path.isabs(nxt) else os.path.join(os.path.dirname(hop), nxt)
    for root in sorted(roots):
        if not root.startswith("/usr") and root != venv_root and os.path.exists(root):
            extra += ["--ro-bind", root, root]
    return ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
            "--symlink", "usr/bin", "/bin", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
            "--ro-bind", venv_root, venv_root, *extra, "--bind", str(workdir), "/work", "--chdir", "/work",
            "--setenv", "HOME", "/tmp", "--setenv", "OMP_NUM_THREADS", "4",
            py, "-I", "-c", PRELUDE + "\n" + code]


def run(code: str, workdir: Path, timeout: int = TIMEOUT_S, use_bwrap: bool | None = None) -> dict:
    workdir = Path(workdir).resolve()
    py = sys.executable
    if use_bwrap is None:
        use_bwrap = sys.platform.startswith("linux") and shutil.which("bwrap") is not None \
            and os.environ.get("WSP2_NO_BWRAP") != "1"
    if use_bwrap:
        cmd = _bwrap_cmd(workdir, py, code)
    else:
        cmd = [py, "-I", "-c", PRELUDE + "\n" + code]
    env = {"PATH": os.environ.get("PATH", ""), "OMP_NUM_THREADS": "4", "PYTHONHASHSEED": "0",
           "SYSTEMROOT": os.environ.get("SYSTEMROOT", "")}
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=workdir, env=env)
        out = p.stdout + (("\n[stderr]\n" + p.stderr[-4000:]) if p.stderr.strip() else "")
    except subprocess.TimeoutExpired:
        out = f"[timed out after {timeout} s]"
    if len(out) > MAX_OUT:
        out = out[:MAX_OUT] + f"\n[output cut at {MAX_OUT:,} characters]"
    return {"output": out or "(no output)", "seconds": round(time.time() - t0, 2),
            "audit": audit(code), "isolated": bool(use_bwrap)}
