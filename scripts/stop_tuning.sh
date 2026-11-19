#!/bin/bash
# Stop all tuning/sweep drivers AND their evaluate.py children (killing only tune.py leaves
# orphaned evaluations driving cars on the sims, which corrupts any study started afterwards).
pkill -f "roar_racing/tune[.]py"
pkill -f "roar_racing/sweep[.]py"
pkill -f "tune[.]py --study"
sleep 1
pkill -f "roar_racing/evaluate[.]py"
sleep 1
pgrep -af "evaluate[.]py|tune[.]py|sweep[.]py" >/dev/null && echo "still running" || echo "stopped"
# a killed run can leave a sim in a bad state (early phantom crashes on the next run): reset actors
source "$(dirname "$0")/../env.sh" >/dev/null 2>&1
python "$(dirname "$0")/clean_sims.py" 14 2>/dev/null | grep -v WARNING
