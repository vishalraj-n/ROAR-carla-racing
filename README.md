# ROAR Sim Racing (Monza v1.1) — workspace

Goal: win the ROAR Simulation Racing Series Fall 2026 (3 laps of Monza v1.1, CARLA 0.9.12,
scored on simulated time; final submission due 2026-12-11).

## Layout
| Path | What |
|---|---|
| `ROAR_PY/` | official ROAR_PY (git submodule, unmodified, installed editable) |
| `ROAR_Competition/` | official starter kit (vendored); **our submission is `competition_code/`** (fastest, ~315.0 s) |
| `ROAR_Competition/competition_code_safe/` | safe version, ~315.45 s, zero crashes in testing (same code and params, different line) |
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
It installs everything and finishes with a 3-lap test race (prints the race time, ~315.0 s). It is safe to re-run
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
python roar_racing/evaluate.py --log runs/test.npz      # one race with the fastest submission (~315.0 s)
python roar_racing/evaluate.py --comp-dir ROAR_Competition/competition_code_safe --log runs/test_safe.npz  # safe one (~315.45 s)
python roar_racing/analyze.py runs/test.npz --plot      # lap splits, tracking, fence clearance
scripts/sim_pool.sh stop
```

## Two submissions
| Folder | Time (clean) | Crashes in testing | Line |
|---|---|---|---|
| `ROAR_Competition/competition_code/` (fastest) | ~315.0–315.1 s | tiny noise 1/66 (corner-4 spin), standard noise 0/44 | `runs/lines/bo14_kb40.npz` |
| `ROAR_Competition/competition_code_safe/` (safe) | ~315.45 s | tiny noise 0/60, standard noise 0/30, 6-tick hand-brake tap at every drift corner 0/14 | `runs/lines/safe_a4.npz` |

Same controller code and `controller_params.json`; the safe line keeps more room to the inside fence at the
corner-4 and corner-5 apexes (step 13). A crash sends the car back to the start (100+ s), so the safe version
is the recommended entry unless a rival is within ~0.5 s. To submit it, use the contents of
`competition_code_safe/` as `competition_code/`. Summer-2026 winner: 319.65 s.

## Pipeline (fastest submission: ~315.0–315.1 s clean, line `runs/lines/bo14_kb40.npz`)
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
8. `roar_racing/corner_bo.py`: per-section Bayesian optimisation judged in the sim (2026-11-22, 318.6 -> 316.3 s).
   The lap is split into 6 sections (the hairpin shares one with the main straight, where its exit speed pays off).
   Every race perturbs all sections at once; each section has its own Optuna study scored only by that section's
   time, so one race feeds all 6 studies. Per corner: apex shift along the track (`shift`), entry/exit lateral
   bumps (inward only: the line already sits on the margins), grip scale (`cs`), braking-decel scale on the
   approach (`brk`, retime `corner_brakes`), and a per-section throttle-cap scale (`ell`, stored as `ell_scale` in
   the line file and read by the controller). `--report` / `--build` assemble the top-5 mean per section; `--src`
   and `--vp` continue from a previous round. Stop it with `scripts/stop_bo.sh`. Rounds bo3 -> bo4 -> bo5 gave
   316.5 s; global `ellipse_alat` x1.15 then 316.3 s (12/12 clean under actuator noise). Further rounds converged.
   Always noise-test a candidate: bo4 ran 317.15 s clean but crashed in 3/4 noisy races.
9. Controller structure found on 2026-11-22/23 (316.3 -> ~314.9 s; all live in `controller.py`, per-station arrays
   live in `racing_line.npz` and are loaded by `submission.py`):
   * throttle-cap SHAPE: frac = (1 - (a_lat/ell)^n)^(1/n) with n = 4 (`ellipse_exp`, per-station `ell_exp` array:
     2 in section 4, where 4 crashed under noise) and `ellipse_preview_s` 0.3 (the cap reads curvature 0.3 s
     ahead). Throttle 0.98 instead of 1.0 costs ~20 % of the acceleration at speed (huge engine braking), so a
     squarer cap that only bites near the grip limit pays: -0.5 s.
   * slip countersteer: `beta_k` -0.25, delta += beta_k * body slip (rad), scaled per station by `bk_scale`
     (0.4 in the hairpin/main-straight section). NEGATIVE = steer further into the turn while sliding; it keeps
     the drifting car closer to the line (cross-track error 1.33 -> 0.97 m in corner 4). Positive crashes at once.
   * learned linear steering residual: per-station weights `w_r`, `w_e1`, `w_e2` (yaw-rate error, lateral error,
     heading error), learned by CMA-ES on section times (`corner_bo.py --res ... --only wr we wh bk`).
   * hand brake on boosted straight approaches (`hb_min_brake`, per-corner `hb_boost` in retime -> `env_scale`):
     +20-27 % straight-line decel, but only ~0.03 s per corner, not in the current submission.
   `corner_bo.py --sampler cma --micro` refines everything per section with CMA-ES; every race gets tiny random
   action noise so chaos-crashes are penalised. `--bk/--xp/--res/--hb` add the per-section knobs above, `--build`
   writes the line plus its `.vp.json` (always pass that as `--vp` when continuing from a built line).
10. Robustness protocol (the sim is NOT bit-deterministic: identical actions diverge after ~35 s):
   `roar_racing/batch_eval.py batch.json --rep 4 --micro 16 --noise 16` = clean runs, tiny action noise
   (0.002: models the sim's own chaos, must be 0 crashes) and standard noise (0.01 steer / 0.03 throttle: stress,
   must not be worse than the current entry). BO winners often pass micro and fail stress (one round: 7/16
   crashes) -> keep only the sections that pass (see `provenance.json`). `variants.py` builds line variants.
   `corner_clear.py` = fence clearance of the car's corners (a 20 deg slide swings the rear out ~1.3 m further
   than the centre-based clearance shows; the Lesmo-1 exit, station ~1416, is the stress-crash spot).
   Sims crash inside UE4 after 1-2 h: `scripts/sim_watchdog.py 2000 2010 2020 2030 &` restarts them.
11. Analysis: `compare_runs.py a.npz b.npz` (metre-by-metre time delta), `slip_report.py` (slip/scrub),
   `evaluate.py --comp-dir DIR` runs any submission folder (e.g. `refs/run_micah`, the 319.65 s winner).
12. Tried on 2026-11-23 and rejected (opt-in controller params, all off by default): full throttle on straights
   (`snap_v`; top speed ~71.5 m/s is a hard cap), countersteer dead-band / quadratic / tanh saturation / slip-rate
   damping (`beta_dead`, `beta_k2`, `beta_sat`, `beta_kd`), hand-brake turn at the hairpin (`hbt_s0/s1`), BO under
   mid-level noise (robust under stress but 1.5 s slower clean), min-curvature line on the long right-hand curve
   after the hairpin (stations 40-360 already near minimum curvature). corner_bo extras: `--capk/--capx`
   (per-corner entry/exit throttle-cap knots ce/cx/ee/ex) and `--cs-range/--brk-range` (wider corner speed /
   braking search). Also flat: per-corner cap knots (bo17), a further full CMA round (bo18: top-5 crashed 2/4
   clean), later braking with a lower apex target (crashes/overshoots), `env_brake_frac` 0.91-0.955.
   Kept: an outward 0.4 m line bump at station 255 (`_bumps [[255, 40, 0.4]]`), where the fence juts in and
   both stress-noise crashes happened: car-corner clearance 0.08 -> 0.44 m for ~0.03 s.
   Known residual risk: corner 4 (station ~700) runs at 24-34 deg peak body slip on normal laps; one micro-noise
   run in ~66 spun there (slip 15 -> 64 deg at full throttle). Softer entry cap there did not reduce the slip.
13. Safe version (2026-11-26), `ROAR_Competition/competition_code_safe/`, line `runs/lines/safe_a4.npz`.
   Disturbance test instead of waiting for rare crashes: `evaluate.py` override `"_kick": {"idx": S, "ticks": N,
   "hb": 1, "laps": [0, 1, 2]}` holds the hand brake for N control ticks when the car reaches station S on each
   lap (induced oversteer, like the real corner-4 spin); `"steer": x` adds a steering kick instead. Batches in
   `runs/safe/`. Findings: the fast line crashes 5/6 with a 4-tick tap at corner 4 (station 690) and survives it
   at the other drift corners. The crash is the car's front inside corner hitting the INSIDE fence at the apex
   (station 719, line 1.28 m from the fence; a 30+ deg over-rotation swings that corner ~2 m sideways), not
   the slide itself: traction control above 28-33 deg did not help, moving the line off the fence did.
   Safe line = fast line + `_bumps [[716, 30, 0.5], [894, 26, 0.3]]` (corner 4 apex 1.28 -> 1.77 m,
   corner 5 apex 1.36 -> 1.65 m; keep the bump clear of the line's opposite-side limit or the clip makes a
   kink and the retime slows the corner, as [894, 30, 0.5] did, +1.8 s). Result: 315.46 s clean, tiny noise
   0/60 crashes (mean 315.59), standard noise 0/30, 6-tick tap at all 7 drift corners 0/14.
   An 8-tick tap still crashes corners 4, 5, Lesmo and 7, so "zero crashes" means a much larger margin, not a proof.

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
