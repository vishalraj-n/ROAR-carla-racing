#!/bin/bash
# Launch N headless Monza servers on ports 2000, 2010, 2020, ... and wait until all are ready.
# Usage: scripts/sim_pool.sh N        (scripts/sim_pool.sh stop   -> kill all)
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PAT='CarlaUE4[.]exe'
if [ "$1" == "stop" ]; then pkill -f "$PAT"; exit 0; fi
N="${1:-4}"
mkdir -p "$ROOT/logs"
for k in $(seq 0 $((N-1))); do
  port=$((2000 + 10*k))
  if ! pgrep -f "$PAT.*-carla-rpc-port=$port " >/dev/null; then
    nohup "$ROOT/start_sim.sh" $port > "$ROOT/logs/sim_$port.log" 2>&1 &
    sleep 2
  fi
done
source "$ROOT/env.sh"
for k in $(seq 0 $((N-1))); do
  port=$((2000 + 10*k))
  for i in $(seq 1 60); do
    python -c "
import carla; c=carla.Client('127.0.0.1',$port); c.set_timeout(5); c.get_world()" 2>/dev/null && { echo "port $port ready"; break; }
    sleep 3
  done
done
