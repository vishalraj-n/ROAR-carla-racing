# ROAR Sim Racing (Monza v1.1) — workspace

Goal: win the ROAR Simulation Racing Series Fall 2026 (3 laps of Monza v1.1, CARLA 0.9.12,
scored on simulated time; final submission due 2026-12-11).

## Layout
| Path | What |
|---|---|
| `ROAR_PY/` | official ROAR_PY (git submodule, unmodified, installed editable) |
| `ROAR_Competition/` | official starter kit (vendored); **our submission is `competition_code/`** |
| `carla/Monza/` | Windows Monza build, run under Wine |
| `roar_racing/` | our tooling: racing line, controller, sysid, evaluation, tuning |
| `runs/` | sysid data, margins, key race logs, submission backups; `runs/lines/` holds only the lines the final submission is built from |
| `scripts/` | sim launch / pool / submission sync |

## Setup (fresh machine)
Not in git (too large / machine-specific): `carla/`, `.venv/`, `tools/` (Wine prefix), `logs/`, `refs/`,
`runs/sweeps/`, `runs/optuna.db`, and most of `runs/lines/`.
```bash
git clone --recurse-submodules <this repo> && cd <repo>
# 1. Monza v1.1 CARLA 0.9.12 build (Windows) from the ROAR docs: https://roar.gitbook.io/roar-competition-documentation/
#    unzip so that carla/Monza/CarlaUE4/Binaries/Win64/CarlaUE4.exe exists
#    (on Windows, just run CarlaUE4.exe; on Linux we run it under Wine 6 with -nullrhi, see start_sim.sh)
# 2. Python 3.8 venv
uv venv --python 3.8 .venv && source .venv/bin/activate
uv pip install -r requirements.txt -e ROAR_PY/roar_py_core -e ROAR_PY/roar_py_carla
# 3. Linux only: export WINEPREFIX=$PWD/tools/wineprefix; wineboot -i
source env.sh && scripts/sim_pool.sh 1 && python roar_racing/evaluate.py --log runs/test.npz
```

## Quick start
```bash
source env.sh                       # ALWAYS: isolates from the ROS2 PYTHONPATH, activates .venv (py3.8)
scripts/sim_pool.sh 6               # 6 headless servers on ports 2000,2010,...,2050
python roar_racing/evaluate.py --log runs/test.npz      # one race with the current submission
python roar_racing/analyze.py runs/test.npz --plot      # lap splits, tracking, fence clearance
scripts/sim_pool.sh stop
```

## Pipeline (current submission: 318.5–318.75 s; summer-2026 winner 319.65 s)
1. `roar_racing/vehicle_model.py`: measured accel(v, throttle), coasting and full-brake tables (v2, 2026-11-18:
   long windows after the 0.06 s + 0.16 s actuator response; `brake_map.py --throttle-map / --brake-curve`).
2. `roar_racing/crash_atlas.py` -> `runs/crash_atlas.npz`: empirical crash map from every logged run;
   `make_margins.py` / the hot-zone map `runs/margins_135_190.npz` give per-station, per-side line margins
   (1.35 m base, 1.9 m at crash hotspots).
3. `roar_racing/min_time_line.py --margin-file ...`: CasADi/IPOPT minimum-time line (point mass, friction ellipse,
   yaw-acceleration limit). Current line: `runs/lines/cm135_190_30.npz` (a_lat 30, yaw-acc 4).
4. `roar_racing/retime.py`: speed profile with per-corner grip scales (`corner_scales`, one per corner region —
   the current line has 10, the hairpin is index 9) and optional per-corner `corner_exps` (trail braking).
5. `roar_racing/controller.py`: speed-scheduled LQR (with lateral-velocity damping `lqr_q2`) + model-inverse
   longitudinal control with a braking envelope; one-tick reverse launch; respawn recovery (teleport detection ->
   brake to rest with straight wheels -> relaunch), which prevents crash loops.
6. `roar_racing/tune.py --space mt --damp --n-cs 10`: Optuna on the sim pool; `export_best.py` exports a trial.
   Stop tuning ONLY with `scripts/stop_tuning.sh` (killing tune.py alone leaves evaluations running on the sims;
   it also resets the sims via `scripts/clean_sims.py` — a killed run can cause phantom crashes on the next one).
7. Scrub-aware line pieces: several corners and straights are *power/scrub limited* (full throttle, the car
   still slows; the target speed is unreachable), so the point-mass line's free curvature costs time there.
   `min_time_line.py --scrub 0.35..0.75` adds cornering scrub drag; whole scrub lines crash at a few corners, so
   `splice_line.py` splices them into the base line where they help (see `provenance.json`). Corner regions stay
   pinned to `cm135_190_30` via `vp.regions_src` / `tune.py --regions-src` so the tuned `cs<i>` stay on their corner.
   `section_times.py` gives per-corner section times (~0.05 s noise vs ~0.15 s on the 3-lap total).
8. Analysis: `compare_runs.py a.npz b.npz` (metre-by-metre time delta), `slip_report.py` (slip/scrub),
   `evaluate.py --comp-dir DIR` runs any submission folder (e.g. `refs/run_micah`, the 319.65 s winner).

## Caveats
- The sim runs with `-nullrhi` (no rendering): Wine's D3D11 crashes and DXVK isn't installed.
  Cameras can't be attached, so `evaluate.py` replicates the official `evaluate_solution`
  minus the camera, using the official `RoarCompetitionRule` unchanged.
- Don't use `-quality-level=Low` (it crashes at load).
