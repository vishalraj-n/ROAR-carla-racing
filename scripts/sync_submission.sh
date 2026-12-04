#!/bin/bash
# Copy controller + model + chosen racing line into the competition submission folder.
# Usage: scripts/sync_submission.sh [line.npz] [params.json]
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DST="$ROOT/ROAR_Competition/competition_code_fast"
cp "$ROOT/roar_racing/controller.py" "$DST/racing_controller.py"
cp "$ROOT/roar_racing/vehicle_model.py" "$DST/vehicle_model.py"
cp "$ROOT/roar_racing/lqr_lateral.py" "$DST/lqr_lateral.py"
[ -n "$1" ] && cp "$1" "$DST/racing_line.npz"
[ -n "$2" ] && cp "$2" "$DST/controller_params.json"
echo "synced -> $DST"
