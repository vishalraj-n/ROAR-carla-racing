#!/bin/bash
# Launch the Windows Monza CARLA 0.9.12 server under Wine. Usage: ./start_sim.sh [port] [extra UE4 args]
# Runs without rendering (-nullrhi): no window, no GPU needed, ~1.8 GB RAM per server.
# With no X display (ssh / headless machine) it runs inside a virtual one via xvfb-run.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${1:-2000}"; shift
export WINEPREFIX="$ROOT/tools/wineprefix" WINEDEBUG=-all
WINE=$(command -v wine64 || command -v wine) || { echo "wine not found: run setup/install_linux.sh"; exit 1; }
EXE="$ROOT/carla/Monza/CarlaUE4/Binaries/Win64/CarlaUE4.exe"
[ -f "$EXE" ] || { echo "$EXE missing: run setup/install_linux.sh"; exit 1; }
cd "$(dirname "$EXE")"
CMD=("$WINE" "$PWD/CarlaUE4.exe" CarlaUE4 -carla-rpc-port="$PORT" -windowed -ResX=320 -ResY=240 -nosound -dx11 -nullrhi -unattended "$@")
use_x=0     # use the real display only if one is reachable
if [ -n "$DISPLAY" ]; then
  if command -v xset >/dev/null; then xset q >/dev/null 2>&1 && use_x=1; else use_x=1; fi
fi
if [ $use_x = 0 ] && [ -z "$_ROAR_IN_XVFB" ]; then
  # re-run this script inside a virtual display; xvfb-run's own command line must not contain "CarlaUE4.exe",
  # otherwise `pkill -f CarlaUE4[.]exe` (sim_pool.sh stop) kills xvfb-run too and leaves Xvfb running
  _ROAR_IN_XVFB=1 exec xvfb-run -a "$ROOT/start_sim.sh" "$PORT" "$@"
fi
exec "${CMD[@]}"
