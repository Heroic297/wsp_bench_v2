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

## Part A: what you do (about 2 minutes)

1. Open your normal Hermes on the MSI laptop (the one with the RTX 5090). Any capable
   tool-using orchestrator model works, e.g. GPT-6.1 Sol or DeepSeek V4.1 Flash. The
   orchestrator model only runs commands; the editor under test is always Sol, through its own
   Hermes home (see Step 0.5).
2. Paste the prompt in Part B.
3. Two approvals only you can do. Hermes will show you a one-time code for each:
   - GitHub device login (for cloning this private repo and pushing the results branch).
   - ChatGPT device login for the editor home, `hermes-wspeditor`.

Everything else, Hermes does: installing packages in Ubuntu, finding your Linux home, cloning,
keeping WSL2 alive, and Part C.

---

## Part B: the prompt to paste into Hermes

````text
You are the orchestrator for wsp_bench v2 Phase 0 on this Windows laptop. You run on Windows.
The benchmark runs inside WSL2 Ubuntu, which has no Hermes. Do Step 0 below, then read
docs/HERMES_RUNBOOK.md from the cloned repo and follow Part C, steps 1-7, then STOP and report.

Step 0: set up WSL2 (you do this yourself; ask me only for the two device-login approvals)
0.1 PowerShell: `wsl.exe -l -v`. Find the Ubuntu distro name (call it D; usually Ubuntu) and
    confirm VERSION 2. If the output looks garbled, run `$env:WSL_UTF8=1` first.
0.2 Install packages as root (no sudo password needed this way):
      wsl.exe -d D -u root -- bash -c "apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y bubblewrap git gh python3-venv python3-pip"
0.3 Find the Linux home: `wsl.exe -d D -- bash -lc 'echo $HOME'`. Call it LINUX_HOME.
    Check the GPU: `wsl.exe -d D -- nvidia-smi` must list the RTX 5090 Laptop GPU. If it
    does not, stop and tell me (the Windows NVIDIA driver needs updating).
0.4 Keep WSL2 alive for background jobs. Start a hidden keepalive and leave it running:
      Start-Process wsl.exe -ArgumentList '-d','D','--','sleep','infinity' -WindowStyle Hidden
0.5 GitHub login inside WSL2:
      wsl.exe -d D -- bash -lc "gh auth status || (echo | gh auth login --hostname github.com --git-protocol https --web)"
    Show me the one-time code and URL it prints, wait until I confirm I approved it, then
    run `gh auth setup-git` the same way and clone:
      wsl.exe -d D -- bash -lc "cd ~ && (test -d wsp_bench_v2 || gh repo clone Heroic297/wsp_bench_v2)"
    Never print or copy tokens.
0.6 Editor home on Windows, separate from yours, signed in to ChatGPT:
      $h = "$env:LOCALAPPDATA\hermes-wspeditor"; New-Item -ItemType Directory -Force $h
      $env:HERMES_HOME = $h
      & "$env:LOCALAPPDATA\hermes\bin\hermes.exe" auth add openai-codex
      Remove-Item Env:HERMES_HOME
    Show me the code/URL, wait for my approval. If the login needs an interactive terminal
    you cannot drive, give me those four lines to paste into PowerShell and wait.
    Do not copy credential files from your own Hermes home into this one.
0.7 Read \\wsl.localhost\D\<LINUX_HOME>\wsp_bench_v2\docs\HERMES_RUNBOOK.md (or
    `wsl.exe -d D -- cat <LINUX_HOME>/wsp_bench_v2/docs/HERMES_RUNBOOK.md`) and continue with
    Part C step 1.

How to run commands:
- Repo commands run inside WSL2 through the helper, from your Windows terminal:
    wsl.exe -d D -- <LINUX_HOME>/wsp_bench_v2/scripts/in_env.sh <command...>
  For pipes, use:  ... in_env.sh bash -c '<pipeline>'
  For anything longer than a few minutes, start it in the background:
    ... in_env.sh bg <name> <command...>
  and poll with:  ... in_env.sh tail -5 logs/<name>.log
  If the keepalive from 0.4 has died (`wsl.exe -l --running` no longer lists D between
  your commands), restart it before starting background jobs.
- Commands marked PowerShell run on Windows.

Hard rules:
- You run commands and report. You never write, edit or delete editor replies, transcripts
  (transcript.jsonl), score.json, submission files, or anything under cache/. Never paste the
  contents of cache/ into any model call.
- You are not the editor. Never answer an editor turn yourself or route editor turns to your
  own model; editor turns go only through scripts/hermes_editor_win.sh.
- Do not change code, configs or PREREG.md to make something pass (the only PREREG edit
  allowed is recording the Sol model id and effort in step 4). If a step fails, capture the
  exact command, the error and the last 50 log lines. Try at most one obvious environment fix
  (a missing package or a wrong path). Otherwise stop and report.
- Do not push to main, force-push, make anything public, or spend money. The only push allowed
  is the results branch in step 7.
- Do not run the pilot or final configs. Phase 0 ends at step 7.
- Report numbers verbatim from the JSON and markdown outputs.

Begin with Step 0.1.
````

---

## Part C: the steps Hermes follows

`W` below is shorthand for `wsl.exe -d <D> -- <LINUX_HOME>/wsp_bench_v2/scripts/in_env.sh`, with D and LINUX_HOME from Step 0.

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

### Step 3: reproduce calibration on CPU (no model calls; about 20 hours on the MSI laptop)
```text
W bg calib python -m wsp2 run --config configs/calibration_laptop.yaml --editors configs/editors.scripted.yaml
W tail -3 logs/calib.log                                 # repeat until it prints "... cells done"
W python scripts/compare_calibration.py results/calibration_laptop
```
Your laptop's CPU kernels may not match the sandbox exactly, so small differences are
expected. Report every FLAG row. Do not try to fix them. (Phase 0 result: the laptop admits 56
dev episodes, not 57, and clean-target accuracies shift slightly; the aggregate rows agree within
about 0.03. From then on `results/calibration_laptop` is the reference for runs on the laptop.)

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
Also set `display.final_response_markdown: raw` in `$env:HERMES_HOME\config.yaml`. The default
(`strip`) deletes code fences from the reply, and the harness needs them. If the editor home
reports "no dependency environment", run `hermes.exe pm repair` with `HERMES_HOME` set; if that
fails on a long path, enable Windows long paths (`LongPathsEnabled=1`, needs admin).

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

## Part D: Sol pilot (after Phase 0 review)

Paste into Hermes on the laptop (any orchestrator model):

````text
You are the orchestrator for the wsp_bench v2 Sol pilot on this laptop. Same setup and the same
hard rules as Phase 0 (docs/HERMES_RUNBOOK.md, Part B): you run commands and report; you never
write editor replies, transcripts, scores or anything under cache/; editor turns go only through
scripts/hermes_editor_win.sh; no push to main, no force-push, nothing public, no money.
W = wsl.exe -d Ubuntu -- /home/oweng/wsp_bench_v2/scripts/in_env.sh

1. Make sure the hidden keepalive (wsl.exe -d Ubuntu -- sleep infinity) is running.
   W bash -c 'git checkout main && git pull --ff-only && python -m pytest -q'   (expect 12 passed)
2. Confirm %LOCALAPPDATA%\hermes-wspeditor\config.yaml still has display.final_response_markdown: raw
   and `tools list` there shows nothing enabled. Then re-run the gate:
   W python scripts/editor_canary.py --editors configs/editors.hermes_sol.yaml --editor sol_hermes_win
   It must print "pass": true. If not, stop and report.
3. W bg pilot python -m wsp2 run --config configs/pilot.yaml --editors configs/editors.hermes_sol.yaml --only sol_hermes_win
   Poll with  W tail -5 logs/pilot.log  and  W bash -c 'find results/pilot -name score.json | wc -l'
   (24 cells: 12 episodes x k0, k8; roughly 300 Sol replies). If a ChatGPT usage cap stops it,
   wait and start the same command again; finished cells are skipped. Do not change the config.
   In parallel, score the reference editors on the same episodes (CPU only, no model calls),
   so the pilot report has paired baselines for the power calculation:
   W bg pilotref python -m wsp2 run --config configs/pilot.yaml --editors configs/editors.scripted.yaml --only noop oracle heuristic_suite structured_search es grad_matched
4. W python -m wsp2 report --results results/pilot
   W bash -c 'grep -h audit_flags -r results/pilot --include=score.json'
   After both pilot jobs finish (not during, so timings stay clean), re-run the updated GPU
   checks one after another: W bg gpu08 python -m wsp2.lm.run --gpu-check --model Qwen/Qwen3.5-0.8B
   then the same for Qwen/Qwen3.5-4B. Report each results/gpucheck_*.json verbatim.
5. W bash -c 'git checkout -b runs/laptop-pilot && git add -f results/pilot/report results/gpucheck_*.json logs/pilot.log logs/pilotref.log logs/gpu08.log logs/gpu4.log && git commit -m "Sol pilot from laptop" && git push -u origin runs/laptop-pilot'
6. Report: the editor x arm table from results/pilot/report/report.md verbatim, every audit flag,
   every editor error or retry in logs/pilot.log, total wall time, and any usage-cap pauses. STOP.
````

---

## Later phases (not part of Phase 0; run only after review)

| Phase | Command (via `W`) | Sol replies (approx.) |
|---|---|---|
| Sol pilot | Part D above | about 300 |
| Freeze | fill in the `PREREG.md` TBDs, `python -m wsp2 freeze`, paste the hash into `configs/final.yaml`, then build and pin the test bank on the laptop: `python -m wsp2 bank --config configs/final.yaml --manifest results/final_bank_manifest.json` | 0 |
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
