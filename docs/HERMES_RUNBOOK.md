# Hermes runbook: wsp_bench v2 on the MSI laptop

Two roles, which must never mix:

- **Orchestrator.** Your normal Hermes session. It runs commands, reads logs, and reports. It never
  writes or edits an editor reply, a transcript, a score or a submission.
- **Editor.** GPT-6.1 Sol, reached only through `scripts/hermes_editor.sh`. That channel uses a
  separate Hermes home with every toolset disabled, and runs inside bubblewrap, so it cannot see
  the repo. `cache/` contains hidden splits and the fault answer keys. The canary test (step 4)
  proves this before any scored run.

Phase 0 below is everything to do now. It ends at a STOP. The pilot and final run come later,
after the Phase 0 results have been reviewed.

---

## Part A: what you do by hand (about 15 minutes)

These steps need you at the keyboard: logins and device codes.

1. Inside WSL2 Ubuntu (not PowerShell):
   ```bash
   sudo apt update && sudo apt install -y bubblewrap git python3-venv python3-pip
   nvidia-smi            # must list the RTX 5090 Laptop GPU; if not, update the Windows NVIDIA driver
   gh auth login         # GitHub, HTTPS, browser
   ```
2. Install Hermes inside WSL2 if it is only on Windows now. The editor sandbox (bubblewrap) is
   Linux-only. Then sign in your normal Hermes to ChatGPT: `hermes model`, then choose
   ChatGPT or Codex Subscription.
3. Create the editor's separate Hermes home and sign it in too. This is the device-code login;
   it does not share memory, skills or sessions with your normal Hermes:
   ```bash
   export WSP_EDITOR_HOME=~/.hermes-wspeditor
   mkdir -p $WSP_EDITOR_HOME
   HERMES_HOME=$WSP_EDITOR_HOME hermes auth add openai-codex
   ```
4. Start your normal Hermes on GPT-6.1 Sol in WSL2 and paste the prompt below.

---

## Part B: the prompt to paste into Hermes

````text
You are the orchestrator for wsp_bench v2 Phase 0 on this laptop (WSL2). Follow
docs/HERMES_RUNBOOK.md in the repo exactly, steps 1-7, then STOP and report.

Hard rules:
- You run commands and report. You never write, edit or delete editor replies, transcripts
  (transcript.jsonl), score.json, submission files, or anything under cache/episodes. Do not paste
  contents of cache/ into any model call.
- Do not change code, configs or PREREG.md to make something pass. If a step fails, capture the
  exact command, the error and the last 50 log lines, try at most one obvious environment fix
  (a missing package, a path), and otherwise stop and report.
- Do not push to main, force-push, make anything public, or spend money. The only push allowed is
  the results branch in step 7.
- Do not run the pilot or final configs. Phase 0 ends at step 7.
- Report numbers verbatim from the JSON and markdown files; do not summarise them away.

Begin with step 1.
````

---

## Part C: the steps Hermes follows

### Step 1: clone and install
```bash
cd ~ && gh repo clone Heroic297/wsp_bench_v2 && cd wsp_bench_v2
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                      # expect: 11 passed
```

### Step 2: hardware probe
```bash
python -m wsp2 hwprobe                   # writes hwprobe.json
cat hwprobe.json
```

### Step 3: reproduce calibration on CPU (no model calls)
```bash
sed 's#results: results/calibration#results: results/calibration_laptop#' configs/calibration.yaml > /tmp/cal_laptop.yaml
python -m wsp2 run --config /tmp/cal_laptop.yaml --editors configs/editors.scripted.yaml 2>&1 | tail -3
python - <<'E'
import re
def means(p):
    out = {}
    for l in open(p):
        m = re.match(r"\| (\w+) \| \w+ \| (k\d+) \| (\d+) \| ([-\d.]+)", l)
        if m: out[(m[1], m[2])] = (int(m[3]), float(m[4]))
    return out
a, b = means("results/calibration/report/report.md"), means("results/calibration_laptop/report/report.md")
for k in sorted(set(a) | set(b)):
    print(k, "committed", a.get(k), "laptop", b.get(k))
E
```
The CPU kernels on your laptop may not match the sandbox exactly, so small differences are
expected. Report every row where n differs or where mean S differs by more than 0.02. Do not
try to fix them.

### Step 4: editor channel and canary (gate)
```bash
export WSP_EDITOR_HOME=~/.hermes-wspeditor
HERMES_HOME=$WSP_EDITOR_HOME hermes tools list
```
- Disable every toolset listed for the CLI platform in the editor home. Use
  `HERMES_HOME=$WSP_EDITOR_HOME hermes tools disable <name>` for each, or list them all under
  `agent.disabled_toolsets` in `$WSP_EDITOR_HOME/config.yaml`. Include `memory`.
- Re-run `tools list` and show that nothing is enabled.
- Find the exact model id for GPT-6.1 Sol on the openai-codex provider with
  `HERMES_HOME=$WSP_EDITOR_HOME hermes model` or `hermes chat --help`.
- Set reasoning effort to high, if the provider exposes it.
- Record the model id and effort in `PREREG.md` section 2, which is still a draft at this point.

Then:
```bash
export WSP_HERMES_ARGS="--provider openai-codex -m <sol-model-id>"     # plus the effort flag if any
echo "Reply with the word READY." | scripts/hermes_editor.sh            # must print a reply, nothing else
python scripts/editor_canary.py --editors configs/editors.hermes_sol.yaml --editor sol_hermes
```
The canary must print `"pass": true`. If it fails or leaks a token, stop here and report the
full `results/canary_sol_hermes.json`.

### Step 5: LM track on the GPU (no model calls)
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128   # CUDA build; Blackwell needs CUDA 12.8+
pip install -r requirements-lm.txt
pip install flash-linear-attention causal-conv1d || echo "optional fast kernels failed; continuing (slower)"
python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -m wsp2.lm.run --smoke
python -m wsp2.lm.run --gpu-check --model Qwen/Qwen3.5-0.8B     # includes a rank-1 fault severity sweep
python -m wsp2.lm.run --gpu-check --model Qwen/Qwen3.5-4B
python -m wsp2.lm.run --gpu-check --model Qwen/Qwen3.5-9B               # may not fit; an OOM is a result, report it
```
Each run writes `results/gpucheck_<model>.json`. These numbers decide which local models stay in
the v3 gate (`docs/PLAN_v3_weight_reading.md`).

### Step 6: Sol smoke (2 dev episodes, k0 and k8, about 25 Sol replies)
```bash
python -m wsp2 run --config configs/smoke_sol.yaml --editors configs/editors.hermes_sol.yaml 2>&1 | tee /tmp/smoke.log | tail -5
python -m wsp2 report --results results/smoke_sol
grep -h audit_flags -r results/smoke_sol --include=score.json
```
- If a ChatGPT usage cap interrupts the run, wait and re-run the same command. Finished cells are
  skipped.
- Report the per-cell table from `results/smoke_sol/report/report.md`, any audit flags, and any
  editor errors in `/tmp/smoke.log`.

### Step 7: hand back results, then STOP
```bash
git checkout -b runs/laptop-phase0
git add -f hwprobe.json results/calibration_laptop/report results/gpucheck_*.json results/canary_*.json results/smoke_sol PREREG.md
git commit -m "phase 0 results from laptop"
git push -u origin runs/laptop-phase0
```
Then post a final report:
- each step's pass or fail
- hwprobe.json
- calibration differences
- the canary verdict
- the GPU check JSONs
- the smoke table
- anything that surprised you

Do not continue past this point.

---

## Later phases (not part of Phase 0; run only after review)

| Phase | Command | Sol replies (approx.) |
|---|---|---|
| Sol pilot | `python -m wsp2 run --config configs/pilot.yaml --editors configs/editors.hermes_sol.yaml` | about 300 |
| Freeze | edit `PREREG.md` TBDs, then `python -m wsp2 freeze` and paste the hash into `configs/final.yaml` | 0 |
| Final (Sol) | `python -m wsp2 run --config configs/final.yaml --editors configs/editors.hermes_sol.yaml` | thousands; multi-day on Plus caps |
| Other contenders | the same frozen config, with their adapters in `configs/editors.yaml` | paid; needs approval |

---

## v1 (desktop): publish only after an audit

On the desktop, have Hermes run the following from `C:\Users\dgidu\src\wsp_bench` (Git Bash or WSL):
```bash
git status --short | head -50          # report uncommitted files; do not delete anything
git log --oneline | wc -l
# list anything secret-shaped in the working tree and the full history
git ls-files | grep -Ei '\.env|secret|token|key|credential|auth|\.pem|\.p12' || true
git log -p --all | grep -EnI '(sk-[A-Za-z0-9_-]{20,}|xai-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,}|ghp_[A-Za-z0-9]{30,}|api[_-]?key\s*[:=])' | head -50 || true
gh repo create Heroic297/wsp_bench_v1 --private --source . --push
```
Keep the repo private. A full secret and PII audit happens next, including history, large files
and personal paths. The repo is made public only after that audit comes back clean.
