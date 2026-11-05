#!/usr/bin/env bash
# Editor channel for the `command` adapter: full transcript on stdin -> one reply on stdout.
#
# The model that answers here must be a plain, tool-less completion that cannot see this repo
# (cache/ holds hidden splits and fault ground truth). Three layers enforce that:
#   1. a dedicated Hermes home (WSP_EDITOR_HOME, default ~/.hermes-wspeditor) whose config
#      disables every toolset, with memory, skills and context files off (HERMES_IGNORE_RULES);
#   2. bubblewrap: $HOME, /mnt (Windows drives under WSL), /tmp and the repo are replaced by
#      empty tmpfs; only the editor home and a scratch dir are visible;
#   3. scripts/editor_canary.py, which must pass before any scored run.
#
# Env:
#   WSP_HERMES_ARGS   extra args for `hermes chat`, e.g. "--provider openai-codex -m <sol-model-id>"
#   WSP_EDITOR_HOME   Hermes home for the editor channel (default ~/.hermes-wspeditor)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EHOME="${WSP_EDITOR_HOME:-$HOME/.hermes-wspeditor}"
ARGS="${WSP_HERMES_ARGS:-}"
HERMES="$(command -v hermes)" || { echo "hermes not on PATH" >&2; exit 2; }
HERMES_REAL="$(readlink -f "$HERMES")"
[ -d "$EHOME" ] || { echo "editor home $EHOME missing (see docs/HERMES_RUNBOOK.md step 4)" >&2; exit 2; }

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
cat > "$WORK/prompt.md"

# Directories that must stay visible for hermes itself to run (its venv / launcher).
EXTRA=()
for d in "$(dirname "$HERMES")" "$(dirname "$HERMES_REAL")" "$HOME/.local" "$HOME/.hermes/hermes-agent"; do
  [ -e "$d" ] && EXTRA+=(--ro-bind "$d" "$d")
done

# shellcheck disable=SC2086
exec bwrap --die-with-parent --unshare-pid --unshare-ipc \
  --ro-bind / / --dev /dev --proc /proc \
  --tmpfs /tmp --tmpfs /mnt --tmpfs "$HOME" --tmpfs "$REPO" \
  "${EXTRA[@]}" \
  --bind "$EHOME" "$EHOME" \
  --bind "$WORK" /tmp/work --chdir /tmp/work \
  --setenv HOME "$HOME" --setenv HERMES_HOME "$EHOME" --setenv HERMES_IGNORE_RULES 1 \
  "$HERMES" chat --query-file /tmp/work/prompt.md -Q $ARGS
