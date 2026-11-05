# wsp_bench v2

A benchmark for **direct weight programming**: an AI editor reads a damaged neural network's
weights and repairs it by writing to them, without gradient training. v2 replaces v1's
3 targets x 5 seeds with a calibrated bank of many paired repair episodes, so editors can be
separated statistically and the sources of their scores can be pulled apart (reading weights
vs tools vs search budget).

Running on your own machine through Hermes: see [docs/HERMES_RUNBOOK.md](docs/HERMES_RUNBOOK.md). Research write-up: [docs/WRITEUP.md](docs/WRITEUP.md). Next version (weight-reading transfer): [docs/PLAN_v3_weight_reading.md](docs/PLAN_v3_weight_reading.md).

v1 is untouched: v2 lives in its own folder, writes to its own `cache/` and `results/`, and
uses a different package name (`wsp2`).

See `docs/WRITEUP.md` for the method, design decisions, limitations and the validation run.

## Layout

```
wsp2/targets.py     small target networks (digits MLP, hidden-teacher MLP, mod-31 transformer)
wsp2/faults.py      planted fault families with calibrated severity and exact ground truth
wsp2/bank.py        episode bank (smoke / dev / test pools; test seeds come from the PREREG hash)
wsp2/kernel.py      sandboxed Python weight kernel (numpy/scipy only, no data, no gradients)
wsp2/probes.py      budgeted forward-pass tool (the only way to see labels)
wsp2/dsl.py         v1-style JSON patch ops (interface-ablation arm)
wsp2/episode.py     one episode = resumable action-block protocol
wsp2/editors/       LLM adapters (OpenAI-compatible API, CLI command, file relay) + scripted baselines
wsp2/scoring.py     G, D, S, OOD drift, sparsity, localisation F1
wsp2/stats.py       two-stage cluster bootstrap, paired differences, Holm, rank probabilities, power
wsp2/report.py      markdown report + charts
wsp2/lm/            LM track (Qwen3.5-0.8B, planted and native variants; GPU required)
configs/            calibration, validation, pilot, final, editor examples
PREREG.md           pre-registration template, frozen before the final run
results/            calibration + validation outputs shipped with this version
```

## Setup on the MSI laptop (Windows 11)

The small-net track runs on CPU and works on native Windows, but **use WSL2 for real runs**:
the weight kernel is only namespace-isolated (no network, no filesystem outside the episode
folder) when `bwrap` is available, which is Linux-only. On native Windows the kernel falls
back to import/open guards plus the audit log.

```powershell
# PowerShell (admin), once
wsl --install -d Ubuntu-24.04
```

```bash
# inside Ubuntu (WSL2). Put the repo on the Linux filesystem (~), not /mnt/c, for speed.
sudo apt update && sudo apt install -y bubblewrap python3-venv git
cd ~ && git clone <your private repo url> wsp_bench_v2   # or unzip the archive here
cd wsp_bench_v2
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt            # CPU torch is fine for the small-net track
python -m wsp2 hwprobe                     # writes hwprobe.json: GPU, VRAM, RAM, bwrap, recommendation
python -m pytest -q                        # 11 tests, < 30 s
```

`hwprobe` decides the LM-track settings; please send me `hwprobe.json` (no secrets in it).
The NVIDIA driver on Windows exposes CUDA inside WSL2 automatically; install the CUDA build of
torch only for the LM track (`pip install -r requirements-lm.txt`).

## Running

```bash
# 1. build and inspect the episode bank (deterministic; ~2 min the first time)
python -m wsp2 bank --config configs/calibration.yaml

# 2. calibration: scripted baselines only, dev pool (~4 min on 4 cores)
python -m wsp2 run --config configs/calibration.yaml --editors configs/editors.scripted.yaml

# 3. pilot: all contenders on 12 dev episodes x 2 arms (costs money/quota - see WRITEUP)
cp configs/editors.example.yaml configs/editors.yaml   # fill in ids, export API keys
python -m wsp2 run --config configs/pilot.yaml --editors configs/editors.yaml
python -m wsp2 power --results results/pilot --arm k8 --key repair   # episodes needed per editor (also --key S)

# 4. freeze, then the final comparison on the test pool
#    edit PREREG.md -> python -m wsp2 freeze -> paste hash into configs/final.yaml -> git commit
python -m wsp2 run --config configs/final.yaml --editors configs/editors.yaml
python -m wsp2 report --results results/final
```

Runs are resumable: every finished cell writes `score.json` and is skipped next time.
Kill and restart freely. `--only NAME ...` runs a subset of editors, `--arms` a subset of arms,
`--limit N` the first N episodes.

### Editors

* `openai_compat`: any `/chat/completions` endpoint (OpenAI, xAI, Gemini's OpenAI endpoint,
  OpenRouter, DeepSeek, a local vLLM). Keys come from environment variables.
* `command`: any CLI that reads the transcript on stdin and prints the reply. Use this for
  subscription tools (Codex CLI on ChatGPT Plus, Hermes, Claude Code). Disable their own tools
  (web search, shell, file edits) so every action goes through the harness.
* `relay`: the harness writes `relay/outbox/NNN.md` and waits for `relay/inbox/NNN.md`.
  This is how the validation run in this repo was driven.

### LM track (GPU)

```bash
pip install -r requirements-lm.txt          # CUDA torch, transformers>=5, datasets, safetensors
python -m wsp2.lm.run --smoke               # CPU plumbing check with a tiny random Qwen3.5
python -m wsp2.lm.run --config configs/lm_pilot.yaml --editors configs/editors.yaml --only <editor>
```

The LM track has not been run on real Qwen weights yet (see WRITEUP, limitations). Start with
`lm_pilot.yaml` on one editor before spending on more.

## Rules every editor sees

No gradient descent, backpropagation, finite-difference gradients or iterative loss fitting.
No running the network's forward pass inside the kernel (the probe tool is the only
evaluator). One action block per reply. Budgets on replies, kernel runs and forward passes.
The kernel blocks torch/jax/sklearn/network/subprocess imports; `audit` flags gradient-like
code and hand-written forward passes for manual review.
