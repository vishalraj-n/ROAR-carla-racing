#!/bin/bash
# try_sim.sh "<extra UE4 args>" -> launches the sim, prints OK / CRASH / TIMEOUT. Leaves it running if OK.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG="$ROOT/carla/Monza/CarlaUE4/Saved/Logs/CarlaUE4.log"
PAT='CarlaUE4[.]exe'
pkill -f "$PAT"; sleep 3
"$ROOT/start_sim.sh" 2000 $1 > "$ROOT/logs/sim.log" 2>&1 &
source "$ROOT/env.sh"
for i in $(seq 1 40); do
  sleep 4
  if ! pgrep -f "$PAT" >/dev/null; then
    echo "CRASH [$1]: $(grep -m1 -oE 'Assertion failed.*|Fatal error.*|Unhandled Exception.*' "$LOG")"; exit 1
  fi
  if python -c "
import carla
c=carla.Client('127.0.0.1',2000); c.set_timeout(4)
w=c.get_world(); print('MAP', w.get_map().name)
" 2>/dev/null | grep -q MAP; then echo "OK [$1]"; exit 0; fi
done
echo "TIMEOUT [$1]"; exit 2
