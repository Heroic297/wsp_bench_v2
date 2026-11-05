#!/usr/bin/env bash
# Run one command inside the repo's WSL2 environment (used by a Windows-side Hermes):
#   wsl.exe -d Ubuntu -- /home/<you>/wsp_bench_v2/scripts/in_env.sh python -m pytest -q
#   wsl.exe -d Ubuntu -- /home/<you>/wsp_bench_v2/scripts/in_env.sh bash -c 'cmd1 | tail -3'
#   wsl.exe -d Ubuntu -- /home/<you>/wsp_bench_v2/scripts/in_env.sh bg run1 python -m wsp2 run ...
#     ("bg NAME cmd..." starts a detached job logging to logs/NAME.log; poll with: tail logs/NAME.log)
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[ -f .venv/bin/activate ] && . .venv/bin/activate
[ -f ~/.wsp_env ] && . ~/.wsp_env
if [ "${1:-}" = bg ]; then
  name="$2"; shift 2; mkdir -p logs
  setsid nohup "$@" > "logs/$name.log" 2>&1 < /dev/null &
  echo "started $name (pid $!), log: logs/$name.log"
  exit 0
fi
exec "$@"
