#!/usr/bin/env bash
# Run one command inside the repo's WSL2 environment (used by a Windows-side Hermes):
#   wsl.exe -d Ubuntu -- /home/<you>/wsp_bench_v2/scripts/in_env.sh python -m pytest -q
#   wsl.exe -d Ubuntu -- /home/<you>/wsp_bench_v2/scripts/in_env.sh bash -c 'cmd1 | tail -3'
#   wsl.exe -d Ubuntu -- /home/<you>/wsp_bench_v2/scripts/in_env.sh bg run1 python -m wsp2 run ...
#     ("bg NAME cmd..." starts a detached job logging to logs/NAME.log; poll with: tail logs/NAME.log)
#   ... in_env.sh status NAME      (is the job still running?)
# Background jobs run as systemd --user units (wsp-NAME), because WSL kills setsid/nohup children
# when the launching wsl.exe exits. A Windows-side keepalive (wsl.exe ... sleep infinity) must
# still hold the VM up. Falls back to setsid if systemd is not running in the distro.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[ -f .venv/bin/activate ] && . .venv/bin/activate
[ -f ~/.wsp_env ] && . ~/.wsp_env
if [ "${1:-}" = status ]; then
  systemctl --user is-active "wsp-$2" 2>/dev/null || echo "not a systemd job (or finished)"; exit 0
fi
if [ "${1:-}" = bg ]; then
  name="$2"; shift 2; mkdir -p logs
  if systemctl --user is-system-running >/dev/null 2>&1 || [ "$(systemctl --user is-system-running 2>/dev/null)" = degraded ]; then
    systemctl --user reset-failed "wsp-$name" 2>/dev/null || true
    systemd-run --user --quiet --collect --unit "wsp-$name" -p WorkingDirectory="$PWD" \
      bash -c 'exec "$0" "$@" > "logs/'"$name"'.log" 2>&1 < /dev/null' "$PWD/scripts/in_env.sh" "$@"
    echo "started $name as systemd unit wsp-$name, log: logs/$name.log"
  else
    setsid nohup "$@" > "logs/$name.log" 2>&1 < /dev/null &
    echo "started $name (pid $!, no systemd: dies if WSL shuts down), log: logs/$name.log"
  fi
  exit 0
fi
exec "$@"
