#!/usr/bin/env bash
# Editor channel for the `command` adapter when Hermes is installed on Windows and the benchmark
# runs in WSL2. Full transcript on stdin -> one reply on stdout.
#
# The benchmark, the bank and the Python kernel (Sol's code) stay inside WSL2 under bubblewrap.
# Only the model call crosses to Windows: hermes.exe is run with a dedicated Hermes home whose
# config disables every toolset, with memory, skills and context files off. bubblewrap cannot wrap
# a Windows process, so editor isolation here rests on that tool-less home, and
# scripts/editor_canary.py must pass before any scored run.
#
# Env:
#   WSP_HERMES_ARGS      extra args for `hermes chat`, e.g. "--provider openai-codex -m <sol-model-id>"
#   WSP_HERMES_EXE       Linux path to hermes.exe (default: %LOCALAPPDATA%\hermes\bin\hermes.exe)
#   WSP_EDITOR_HOME_WIN  Windows path of the editor's Hermes home (default: %LOCALAPPDATA%\hermes-wspeditor)
set -euo pipefail

# </dev/null: cmd.exe otherwise drains the prompt piped into this script.
win_env() { cmd.exe /d /c "echo %$1%" </dev/null 2>/dev/null | tr -d '\r'; }
LOCALAPPDATA_WIN="${LOCALAPPDATA_WIN:-$(win_env LOCALAPPDATA)}"
[ -n "$LOCALAPPDATA_WIN" ] || { echo "cannot read %LOCALAPPDATA% via cmd.exe (WSL interop off?)" >&2; exit 2; }
LAD="$(wslpath -u "$LOCALAPPDATA_WIN")"
EXE="${WSP_HERMES_EXE:-$LAD/hermes/bin/hermes.exe}"
EHOME_WIN="${WSP_EDITOR_HOME_WIN:-$LOCALAPPDATA_WIN\\hermes-wspeditor}"
[ -x "$EXE" ] || { echo "hermes.exe not found at $EXE" >&2; exit 2; }
[ -d "$(wslpath -u "$EHOME_WIN")" ] || { echo "editor home $EHOME_WIN missing (runbook part A)" >&2; exit 2; }

# Empty scratch folder on the Windows side: the prompt file and the working directory.
WORK="$LAD/Temp/wsp_editor/$(date +%s%N)-$$"
mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT
cat > "$WORK/prompt.md"
PROMPT_WIN="$(wslpath -w "$WORK/prompt.md")"

cd "$WORK"
export HERMES_HOME="$EHOME_WIN" HERMES_IGNORE_RULES=1 PYTHONUTF8=1 PYTHONIOENCODING=utf-8
export WSLENV="HERMES_HOME:HERMES_IGNORE_RULES:PYTHONUTF8:PYTHONIOENCODING${WSLENV:+:$WSLENV}"
# shellcheck disable=SC2086
"$EXE" chat --query-file "$PROMPT_WIN" -Q ${WSP_HERMES_ARGS:-} | tr -d '\r'
