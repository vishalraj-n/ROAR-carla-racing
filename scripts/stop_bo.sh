#!/bin/bash
# Stop a running corner_bo.py optimisation and the races it started (run as a script so pkill can't match the caller).
pkill -f "corner_bo[.]py"
sleep 1
pkill -f "roar_racing/evaluate[.]py"
exit 0
