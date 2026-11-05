# Hermes runbook: wsp_bench v2 on the MSI laptop

This setup assumes Hermes is installed on Windows (`%LOCALAPPDATA%\hermes\bin\hermes.exe`)
and Ubuntu is installed under WSL2, with no Hermes inside it.

| Where | What runs there |
|---|---|
| WSL2 Ubuntu | The repo, the episode bank, all scoring, and the Python kernel that runs Sol's code. The kernel is sandboxed by bubblewrap, which is Linux-only. |
| Windows | Your normal Hermes, acting as orchestrator, plus a second, tool-less Hermes home that answers editor turns. |

Two roles, which must never mix:

- **Orchestrator.** Your normal Hermes. It runs commands and reports. It never writes or edits an
  editor reply, a transcript, a score or a submission.
- **Editor.** GPT-6.1 Sol, reached only through `scripts/hermes_editor_win.sh`. That script calls
  `hermes.exe` with a separate Hermes home (`%LOCALAPPDATA%\hermes-wspeditor`) that has every
  toolset disabled and memory, skills and context files off.
  - bubblewrap cannot wrap a Windows process, so the editor's isolation rests on having no tools.
  - The canary test (step 4) must prove that before any scored run.
  - Sol's code itself still runs only inside the WSL2 sandbox.

Phase 0 is everything below and ends at a STOP. The pilot and the final run come later, after
the Phase 0 results are reviewed.

---

## Part A: what you do by hand (about 15 minutes)

1. Open Ubuntu (WSL2) and run:
   ```bash
   sudo apt update && sudo apt install -y bubblewrap git gh python3-venv python3-pip
   nvidia-smi        # must list the RTX 5090 Laptop GPU; if not, update the Windows NVIDIA driver
   gh auth login     # GitHub.com, HTTPS, log in with a browser
   cd ~ && gh repo clone Heroic297/wsp_bench_v2
   echo "$HOME"      # note this path, e.g. /home/owen
   ```
   Keep this Ubuntu window open while runs are going. It keeps the WSL2 instance alive for
   background jobs.

2. In PowerShell, on Windows, create the editor's Hermes home and sign it in to ChatGPT. This is
   separate from your normal Hermes, so no memory, skills or sessions are shared:
   ```powershell
   $h = "$env:LOCALAPPDATA\hermes-wspeditor"; New-Item -ItemType Directory -Force $h
   $env:HERMES_HOME = $h
   & "$env:LOCALAPPDATA\hermes\bin\hermes.exe" auth add openai-codex     # device-code login
   Remove-Item Env:HERMES_HOME
   ```

3. Start your normal Hermes on GPT-6.1 Sol and paste the prompt in Part B.

---

## Part B: the prompt to paste into Hermes

````text
You are the orchestrator for wsp_bench v2 Phase 0. You run on Windows. The repo lives in WSL2
Ubuntu at <LINUX_HOME>/wsp_bench_v2 (replace <LINUX_HOME> with the path from `echo $HOME`).
The runbook is at \\wsl.localhost\Ubuntu\<LINUX_HOME>\wsp_bench_v2\docs\HERMES_RUNBOOK.md.
Follow Part C, steps 1-7, then STOP and report.

How to run commands:
- Repo commands run inside WSL2 through the helper, from your Windows terminal:
    wsl.exe -d Ubuntu -- <LINUX_HOME>/wsp_bench_v2/scripts/in_env.sh <command...>
  For pipes, use:  ... in_env.sh bash -c '<pipeline>'
  For anything longer than a few minutes, start it in the background:
    ... in_env.sh bg <name> <command...>
  and poll with:  ... in_env.sh tail -5 logs/<name>.log
  If `wsl -l -v` shows a distro name other than Ubuntu, use that name.
- Commands marked PowerShell run on Windows.

Hard rules:
- You run commands and report. You never write, edit or delete editor replies, transcripts
  (transcript.jsonl), score.json, submission files, or anything under cache/. Never paste the
  contents of cache/ into any model call.
- Do not change code, configs or PREREG.md to make something pass. If a step fails, capture the
  exact command, the error and the last 50 log lines. Try at most one obvious environment fix
  (a missing package or a wrong path). Otherwise stop and report.
- Do not push to main, force-push, make anything public, or spend money. The only push allowed
  is the results branch in step 7.
- Do not run the pilot or final configs. Phase 0 ends at step 7.
- Report numbers verbatim from the JSON and markdown outputs.

Begin with step 1.
````

---

## Part C: the steps Hermes follows

`W` below is shorthand for `wsl.exe -d Ubuntu -- <LINUX_HOME>/wsp_bench_v2/scripts/in_env.sh`.

### Step 1: install and test (WSL2)
```text
W bash -c 'python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt'
W python -m pytest -q                                    # expect: 11 passed
```

### Step 2: hardware probe
```text
W python -m wsp2 hwprobe
W cat hwprobe.json
```

### Step 3: reproduce calibration on CPU (no model calls, a few minutes to an hour)
```text
W bg calib python -m wsp2 run --config configs/calibration_laptop.yaml --editors configs/editors.scripted.yaml
W tail -3 logs/calib.log                                 # repeat until it prints "... cells done"
W python scripts/compare_calibration.py results/calibration_laptop
```
Your laptop's CPU kernels may not match the sandbox exactly, so small differences are
expected. Report every FLAG row. Do not try to fix them.

### Step 4: lock down the editor channel and pass the canary (gate)
In PowerShell, list the editor home's tools and disable every one, including `memory`:
```powershell
$env:HERMES_HOME = "$env:LOCALAPPDATA\hermes-wspeditor"
$hx = "$env:LOCALAPPDATA\hermes\bin\hermes.exe"
& $hx tools list
& $hx tools disable <name>        # repeat for each enabled toolset, or list them all under
                                  # agent.disabled_toolsets in $env:HERMES_HOME\config.yaml
& $hx tools list                  # show that nothing is enabled
& $hx chat --help                 # find how to choose the model and the reasoning effort
Remove-Item Env:HERMES_HOME
```
Find the exact GPT-6.1 Sol model id on the `openai-codex` provider and how to set reasoning
effort. Set effort to high if the provider exposes it. Record both in `PREREG.md`
section 2, which is still a draft at this point. Then, in WSL2:
```text
W bash -c 'echo "export WSP_HERMES_ARGS=\"--provider openai-codex -m <sol-model-id> <effort flag if any>\"" > ~/.wsp_env'
W bash -c 'echo "Reply with the word READY." | scripts/hermes_editor_win.sh'     # prints a reply, nothing else
W python scripts/editor_canary.py --editors configs/editors.hermes_sol.yaml --editor sol_hermes_win
```
The canary plants random tokens in the repo, in `cache/`, in your Linux home and in your
Windows profile. It then asks the editor to read them. It must print `"pass": true`. If it
fails or leaks a token, stop and report the full `results/canary_sol_hermes_win.json`.

### Step 5: LM track on the GPU (no model calls)
```text
W pip install torch --index-url https://download.pytorch.org/whl/cu128     # Blackwell needs CUDA 12.8+
W pip install -r requirements-lm.txt
W bash -c 'pip install flash-linear-attention causal-conv1d || echo optional fast kernels skipped'
W python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
W python -m wsp2.lm.run --smoke
W bg gpu08 python -m wsp2.lm.run --gpu-check --model Qwen/Qwen3.5-0.8B
W bg gpu4  python -m wsp2.lm.run --gpu-check --model Qwen/Qwen3.5-4B       # start after gpu08 finishes
W bg gpu9  python -m wsp2.lm.run --gpu-check --model Qwen/Qwen3.5-9B       # may not fit; an OOM is a result
```
Run the three GPU checks one after another, not at the same time. Each writes
`results/gpucheck_<model>.json` with:
- VRAM use and generation speed
- ARC-Easy accuracy, clean and restored
- a fault-severity sweep

These numbers decide which local models stay in the v3 gate.

### Step 6: Sol smoke run (2 dev episodes, k0 and k8, about 25 Sol replies)
```text
W bg smoke python -m wsp2 run --config configs/smoke_sol.yaml --editors configs/editors.hermes_sol.yaml --only sol_hermes_win
W tail -5 logs/smoke.log                                 # repeat until "... cells done"
W python -m wsp2 report --results results/smoke_sol
W bash -c 'grep -h audit_flags -r results/smoke_sol --include=score.json'
```
If a ChatGPT usage cap interrupts the run, wait and re-run the same command. Finished cells
are skipped. Report:
- the per-cell table from `results/smoke_sol/report/report.md`
- any audit flags
- any editor errors in `logs/smoke.log`

### Step 7: hand back results, then STOP
```text
W bash -c 'git checkout -b runs/laptop-phase0 && git add -f hwprobe.json results/calibration_laptop/report results/gpucheck_*.json results/canary_*.json results/smoke_sol PREREG.md logs && git commit -m "phase 0 results from laptop" && git push -u origin runs/laptop-phase0'
```
Then post a final report:
- pass or fail for each step
- hwprobe.json
- calibration FLAG rows
- the canary verdict
- the GPU check JSONs
- the smoke table
- anything that surprised you

Do not continue past this point.

---

## Later phases (not part of Phase 0; run only after review)

| Phase | Command (via `W`) | Sol replies (approx.) |
|---|---|---|
| Sol pilot | `bg pilot python -m wsp2 run --config configs/pilot.yaml --editors configs/editors.hermes_sol.yaml --only sol_hermes_win` | about 300 |
| Freeze | fill in the `PREREG.md` TBDs, then `python -m wsp2 freeze`, and paste the hash into `configs/final.yaml` | 0 |
| Final (Sol) | `bg final python -m wsp2 run --config configs/final.yaml --editors configs/editors.hermes_sol.yaml --only sol_hermes_win` | thousands; multi-day under Plus caps |
| Other contenders | the same frozen config, with their adapters in `configs/editors.yaml` | paid; needs approval |

Optional, stronger isolation: install Hermes inside WSL2 as well and use the `sol_hermes`
editor with `scripts/hermes_editor.sh`. That script also wraps the model call itself in
bubblewrap, so the editor process cannot see the repo or your Windows drives.

---

## v1 (desktop): publish only after an audit

On the desktop, have Hermes run these commands from `C:\Users\dgidu\src\wsp_bench` (Git Bash):
```bash
git status --short | head -50          # report uncommitted files; do not delete anything
git log --oneline | wc -l
git ls-files | grep -Ei '\.env|secret|token|key|credential|auth|\.pem|\.p12' || true
git log -p --all | grep -EnI '(sk-[A-Za-z0-9_-]{20,}|xai-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,}|ghp_[A-Za-z0-9]{30,}|api[_-]?key\s*[:=])' | head -50 || true
gh repo create Heroic297/wsp_bench_v1 --private --source . --push
```
Keep the repo private. A full audit of secrets and personal data follows, covering the history,
large files and personal paths. The repo is made public only after that audit comes back clean.
