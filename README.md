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

## Setup (new machine)
### Linux (Ubuntu 22.04 tested) — one command
```bash
git clone --recurse-submodules https://github.com/vishalraj-n/carla-racing.git
cd carla-racing
./setup/install_linux.sh
```
It installs everything and finishes with a 3-lap test race (prints the race time, ~318.6 s). It is safe to re-run
(finished steps are skipped). What it does:

| Step | What | Where |
|---|---|---|
| 1 | `sudo apt install wine wine64 xvfb unzip curl git` (Wine runs the Windows-only Monza build; Xvfb gives it a virtual screen) | system |
| 2 | fetch the `ROAR_PY` submodule | `ROAR_PY/` |
| 3 | install [uv](https://docs.astral.sh/uv/), create a Python 3.8 env with the pinned packages + ROAR_PY | `.venv/` |
| 4 | download the official Monza v1.1 build (1.85 GB zip, ~5 GB unzipped) | `carla/Monza/` |
| 5 | create the Wine prefix | `tools/wineprefix/` |
| 6 | start one simulator, race the submission, stop it | `runs/install_test.npz` |

Options: `--no-apt` (no sudo; install the apt packages yourself first), `--no-test`,
`--monza-zip PATH` (use a zip you downloaded in a browser from
[Google Drive](https://drive.google.com/file/d/1yb70hklLUsWAsQzeJ86_M6Bos2u2qbfH/view)).

Needs: x86_64, ~10 GB free disk, ~2 GB RAM per simulator. **No GPU or monitor needed**: the simulator runs
with rendering off (`-nullrhi`), and without a display `start_sim.sh` uses a virtual one automatically.

Troubleshooting:
- *Download fails / is an HTML page*: Google Drive throttles big downloads. Download the zip in a browser and
  re-run with `--monza-zip`.
- *Simulator doesn't start*: check `logs/sim_2000.log` and `carla/Monza/CarlaUE4/Saved/Logs/CarlaUE4.log`.
  `wine --version` should work. Don't add `-quality-level=Low` (crashes at load).
- *Python import errors (e.g. from ROS)*: always `source env.sh` first; it clears `PYTHONPATH`.
- *Port already in use / phantom crashes after an interrupted run*: `scripts/sim_pool.sh stop`, then
  `python scripts/clean_sims.py N`.

### Windows (not tested yet)
No Wine needed — Monza is a Windows build. Install [uv](https://docs.astral.sh/uv/) and Git, then in PowerShell:
```powershell
git clone --recurse-submodules https://github.com/vishalraj-n/carla-racing.git; cd carla-racing
uv venv --python 3.8 .venv; .venv\Scripts\activate
uv pip install -r requirements.txt -e ROAR_PY/roar_py_core -e ROAR_PY/roar_py_carla
# download Monza_V1.1.zip (link above) and unzip it into carla\ so that carla\Monza\CarlaUE4.exe exists
carla\Monza\CarlaUE4.exe -carla-rpc-port=2000 -nosound -nullrhi     # leave running; or omit -nullrhi to watch
python roar_racing/evaluate.py --port 2000                          # in a second terminal
```
The `scripts/*.sh` helpers are bash (use Git Bash or WSL); the Python tools work as-is.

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

## Bounded acceleration residual experiment

Optional, evaluation-only correction at the first chicane and hairpin. Four coefficients
weight local position, preview speed error, and recent measured acceleration. The
correction is capped at ±1.5 m/s² and applied before the existing braking and traction
limits. The racing line, target profile, steering, and recovery are unchanged.

```bash
source env.sh
# Diagnose any clean Monza baseline log with a_req and a_des telemetry.
python roar_racing/accel_experiment.py diagnose runs/sweeps/local_residual_v1/baseline.npz
OPENBLAS_NUM_THREADS=1 python roar_racing/tune.py --space accel-residual \
  --study accel_residual_v1 --trials 12 --ports 2050 2060 2070 \
  --safe-clear 1.019 --seed-config runs/seed_accel_residual.json
OPENBLAS_NUM_THREADS=1 python roar_racing/accel_experiment.py verify --study accel_residual_v1 \
  --out runs/sweeps/accel_residual_holdout_v1 --pairs 601:2010 607:2020 613:2030
```

Verification uses two residual-off runs and one candidate per seed, with matching
action noise on the same simulator. The candidate must beat both baselines on every
seed by more than the largest within-seed baseline time spread (at least one 0.05 s
tick), with no worse minimum fence clearance and zero respawns. See `report.json`
in the output directory. The experiment does not update the submitted controller.

## Caveats
- The sim runs with `-nullrhi` (no rendering): Wine's D3D11 crashes and DXVK isn't installed.
  Cameras can't be attached, so `evaluate.py` replicates the official `evaluate_solution`
  minus the camera, using the official `RoarCompetitionRule` unchanged.
- Don't use `-quality-level=Low` (it crashes at load).


### How to visualize?
Terminal 1:
```bash
source env.sh
export WINEPREFIX=$PWD/tools/wineprefix
wine carla/Monza/CarlaUE4/Binaries/Win64/CarlaUE4.exe CarlaUE4 -carla-rpc-port=2000 -windowed -ResX=1280 -ResY=720

```
Terminal 2:
```bash
source env.sh
python roar_racing/evaluate.py --log runs/test.npz
```
