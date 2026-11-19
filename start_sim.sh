#!/bin/bash
# Launch the Windows Monza CARLA 0.9.12 server under Wine. Usage: ./start_sim.sh [port] [extra UE4 args]
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${1:-2000}"; shift
export WINEPREFIX="$ROOT/tools/wineprefix" WINEDEBUG=-all
export DISPLAY="${DISPLAY:-:1}"
cd "$ROOT/carla/Monza/CarlaUE4/Binaries/Win64"
exec wine64 "$PWD/CarlaUE4.exe" CarlaUE4 -carla-rpc-port="$PORT" -windowed -ResX=320 -ResY=240 -nosound -dx11 -nullrhi -unattended "$@"
