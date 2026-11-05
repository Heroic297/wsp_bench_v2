"""Inspect the machine before choosing targets and execution settings.

Writes hwprobe.json and prints a recommendation.  Nothing is assumed about paths: the
project folder is wherever this repo was cloned.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:
        return f"ERR {e!r}"


def probe() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "machine": platform.machine(), "cwd": str(Path.cwd()), "cpu_count": os.cpu_count()}
    rel = platform.release().lower()
    info["wsl"] = "microsoft" in rel or "wsl" in rel
    info["bwrap"] = shutil.which("bwrap") is not None
    try:
        import psutil  # optional
        info["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:
        if Path("/proc/meminfo").exists():
            kb = int(Path("/proc/meminfo").read_text().split()[1])
            info["ram_gb"] = round(kb / 2**20, 1)
    if shutil.which("nvidia-smi"):
        info["nvidia_smi"] = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap",
                                   "--format=csv,noheader"])
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info["gpu"] = {"name": p.name, "vram_gb": round(p.total_memory / 2**30, 1),
                           "capability": f"{p.major}.{p.minor}", "torch_cuda": torch.version.cuda,
                           "bf16": torch.cuda.is_bf16_supported()}
    except Exception as e:
        info["torch"] = f"not importable: {e!r}"
    for mod in ("transformers", "vllm", "safetensors", "accelerate"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except Exception:
            info[mod] = None
    info["recommendation"] = recommend(info)
    return info


def recommend(info) -> dict:
    gpu = info.get("gpu") or {}
    vram = gpu.get("vram_gb", 0)
    rec = {"small_net_track": "CPU is enough (all three targets train in < 1 min each)."}
    if vram >= 20 and gpu.get("bf16"):
        rec["lm_track"] = ("Qwen/Qwen3.5-0.8B in bf16 (~1.6 GB weights). Batched HF generation for probes; "
                           "vLLM under WSL2 for faster final evaluation. Leave >= 8 GB VRAM headroom for KV cache.")
        rec["lm_batch"] = 32
    elif vram >= 8:
        rec["lm_track"] = "Qwen/Qwen3.5-0.8B bf16 with batch 8 HF generation; no vLLM required."
        rec["lm_batch"] = 8
    else:
        rec["lm_track"] = "No usable CUDA GPU: run the small-net track only (LM track disabled)."
        rec["lm_batch"] = 0
    if not info.get("bwrap"):
        rec["isolation"] = ("bwrap not found: kernel runs use import/open guards only. Run inside WSL2 with "
                            "`sudo apt install bubblewrap` for process isolation comparable to the MIT setup.")
    else:
        rec["isolation"] = "bwrap available: kernel runs are namespace-isolated with no network."
    return rec


def main(out="hwprobe.json"):
    info = probe()
    Path(out).write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))
    return info
