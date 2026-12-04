# ROAR Sim Racing (Monza v1.1): development notes

Goal: win the ROAR Simulation Racing Series Fall 2026 (3 laps of Monza v1.1, CARLA 0.9.12,
scored on simulated time; final submission due 2026-12-11).

## Competition submission
**The entry is `ROAR_Competition/competition_code/submission.py`**: one self-contained file (controller code,
racing line and learned policy weights embedded; numpy only) next to the unmodified `competition_runner.py` and
`infrastructure.py`. Run it the standard way: `cd ROAR_Competition/competition_code && python competition_runner.py`.
No extra packages. Instructions for the organisers: [`instruction.txt`](instruction.txt). Everything else in this
repository is development code and alternative entries, not needed for the evaluation.

It is built from the multi-file folder `ROAR_Competition/competition_code_apex_rl/` by
`python roar_racing/make_single_file.py`, and `python roar_racing/check_single_file.py <race log>` checks that
both give identical controls on every tick (recorded and noisy inputs). Expected: ~314.5 s, no collisions.

## Layout
| Path | What |
|---|---|
| `ROAR_PY/` | official ROAR_PY (git submodule, unmodified, installed editable) |
| `ROAR_Competition/` | official starter kit (vendored); **`competition_code/` = the submitted entry** (single-file build of `competition_code_apex_rl/`, ~314.5 s); `competition_code_fast/` = fastest non-RL entry (~315.0 s, the development baseline the tools use) |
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

## Submissions
| Folder | Time (clean) | Crashes in testing | Line |
|---|---|---|---|
| **`ROAR_Competition/competition_code/` (SUBMITTED: single-file build of apex_rl, identical controls)** | **314.45–314.55 s** | **final check 2026-12-04 (official flow, fresh sims): 8/8 races clean, 0 collisions (apex_rl folder: 8/8, 314.50–314.70 s)** | embedded (same as apex_rl) |
| `ROAR_Competition/competition_code_apex_rl/` (source of the submission, multi-file, RL) | 314.50–314.65 s | **tiny noise 0/60 (+42 earlier), standard noise 0/40, corner-4 hand-brake taps 0/6** | `runs/lines/a_apex.npz` + learned residual (soup14) |
| `ROAR_Competition/competition_code_apex_rl_norev/` (RL, no reverse anywhere; fallback only, reverse was ruled allowed) | 315.05–315.15 s | tiny noise 0/36, standard noise 0/20 (+0.70 s paired vs apex_rl: the car idles in neutral until 1.55 s instead of 0.35 s) | same as apex_rl, `launch_reverse_ticks` 0 |
| `ROAR_Competition/competition_code_apex_rl_l10/` (RL + Lesmo bump) | ~314.60 s | tiny noise 0/60, standard noise 0/40 | `runs/lines/a_apex_l10.npz` + soup14 |
| `ROAR_Competition/competition_code_fast/` (no RL, fastest line) | ~315.0–315.1 s | tiny noise 1/66 (corner-4 spin), standard noise 0/44 | `runs/lines/bo14_kb40.npz` |
| `ROAR_Competition/competition_code_safe/` (no RL, safe line) | ~315.45 s | tiny noise 0/60, standard noise 0/30, 6-tick hand-brake tap at every drift corner 0/14 | `runs/lines/safe_a4.npz` |

The RL entries are the safe folder's controller with the A_apex line (fast line + the corner-4 apex bump) and a
small learned residual (SAC policy run as numpy, 31 inputs, acts only from the hairpin to corner 4; see
"Learning-based residual" below). The safe line keeps more room to the inside fence at the corner-4 and corner-5
apexes (step 13). A crash sends the car back to the start (100+ s). To submit another folder, build it into
`competition_code/` with `python roar_racing/make_single_file.py --src <folder>`. Summer-2026 winner: 319.65 s.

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

## Learning-based residual (RL, in progress since 2026-11-29)

SAC (Stable-Baselines3 2.4.1, PyTorch 2.4.1 CPU, Gymnasium 1.0; installed into `.venv` with
`uv pip install --python .venv/bin/python "torch==2.4.1" --index-url https://download.pytorch.org/whl/cpu`
and `uv pip install --python .venv/bin/python "stable-baselines3>=2.3,<2.5" "gymnasium>=0.29,<1.1"`)
learns small corrections on top of the normal controller on the safe line:
- Action (3 numbers in [-1, 1], low-passed by `rl_lpf` 0.7 in the controller): reference shift
  `rl_off_m` x a0 (m, left +), target-speed scale `1 + rl_v x a1`, throttle-cap scale
  `exp(rl_cap x a2)` (sac4: 0.25 m, 0.015, 0 = off). All zero = the normal controller, bit for bit. An optional
  station mask (`--mask`, `controller.station_mask`) scales the action to zero outside chosen stations.
- Observation (31 floats, `RacingController.rl_features`, computed by the controller itself so training and
  the submission see the same numbers): speed, lateral velocity, yaw rate, slip, cross-track and heading
  error, distance to both fences, curvature and planned-speed preview over the next 3 s, last commands,
  last action, measured acceleration.
- Reward per tick: (normal controller's time for the distance just covered - 0.05 s) x 100, from
  `runs/rl/tbase_safe_a4.npz` (60 flying laps, 103.28 +- 0.05 s). Collision (impulse > 100) or spin:
  `--crash-penalty` and a respawn at the start; the normal controller drives to station 300 before the policy
  takes over. A dead sim is relaunched by the env (UE4 GC crash); the env ticks before cleaning up leftover
  cars (a synchronous server shows an empty actor list until it ticks, so killed runs left parked cars).
  Other lines: `--line L.npz --timebase T.npz`, the timebase built from normal races on that line with
  `python roar_racing/rl_env.py timebase <logs> --line L.npz --out T.npz`. Training disturbances:
  `--disturb '{"p": 0.5, "ticks": [2, 6], "ranges": [[2620, 2807], [0, 520]], "noise": 0.002}'`.
- `roar_racing/rl_env.py` (env; `check` = zero action reproduces normal laps: 103.18-103.21 s),
  `rl_train.py` (SAC on N sims, checkpoints + `actor_N.npz` every 100k steps), `rl_watch.py` (races every new
  checkpoint in full official-style races on a spare sim -> `<run>/eval.jsonl`). The exported actor runs in
  numpy (`controller.NumpyPolicy`, no PyTorch needed in the submission); `evaluate.py` override
  `"_rl_policy": "path/actor_N.npz"`.

```bash
python roar_racing/rl_train.py --run runs/rl/sac4 --ports 2000 2010 2020 --steps 6000000 --threads 2 --sde \
  --log-std-init -3 --crash-penalty 200 --learning-starts 10000 \
  --overrides '{"rl_off_m": 0.25, "rl_v": 0.015, "rl_cap": 0.0}' --mask '[[2660, 795]]'
python roar_racing/rl_watch.py runs/rl/sac4 --port 2030          # races every checkpoint (same mask)
python roar_racing/rl_compare.py runs/rl/sac4/actor_300000.npz --n 6 --port 2030   # paired vs normal
python roar_racing/make_rl_submission.py runs/rl/sac4/actor_300000.npz   # -> ROAR_Competition/competition_code_rl
```

Results (2026-11-29/30). Normal controller: safe line 315.35-315.55 s clean, fast line 315.0-315.1 s.
"Paired" = `rl_compare.py`, 6 clean + 6 micro-noise races per arm with the same seeds.

| run | line | change | result | training crashes |
|---|---|---|---|---|
| sac1 | safe | full lap, rl_off 0.5 m, rl_v 0.03, rl_cap 0.25, uniform warmup, crash -300 | 316.65-320 s | 271 in 1M steps |
| sac2 | safe | half authority, gSDE exploration (log std -3), crash -200 | 316.4 s, spins from 400k | 56 in 500k (30 % of laps) |
| sac3 | safe | sac2 without the throttle-cap action | 315.55 s (100k), then 316.3 | 24 in 300k |
| **sac4** | safe | **sac3, policy only acts from the hairpin through corner 4 (`--mask [[2660, 795]]`)** | **paired 315.03 / 315.34 s (-0.43 / -0.20)** | **0 in 600k** |
| sac5 | safe | sac4 with the mask through corner 5 (`[[2660, 1300]]`) | paired -0.21 / -0.13 s | 4 in 300k |
| sac6 | safe | sac4 with rl_v 0.03 | paired 315.02 / 315.34 s, but drifts toward the hairpin fence (1 brush in 8 folder races) | 0 |
| sac7 | fast | sac4 settings on the fast line (mask to corner 4) | paired +0.03 / 0.00 s (no gain) | 6 in 300k (corner 4) |
| **sac8** | fast | **fast line, mask hairpin through corner 3 (`[[2660, 602]]`)** | **paired 314.67 / 314.91 s (-0.33 / -0.28) at 500k** | 1 in 600k |
| sac9 | fast | sac8 from 500k + random hand-brake taps (2-6 ticks, half the laps) and action noise in training | paired 314.66 / 314.95 s at 1M, but a 4-tick tap at corner 4 crashes 3/3 (normal 1/3) | few |
| **sac10** | A_apex | **sac4 settings + training taps on the A_apex line (fast line + corner-4 clearance bump only)** | **paired 314.77 / 315.11 s (-0.47 / -0.23) at 300k**; 500k drifts to 0.98 m from the hairpin fence | 5 in 300k (taps) |
| sac11 | A_apex | sac10 + fence guard `rl_fence_min` 1.5 m, seed 1 | no better: 314.8-315.3 s, 400k spun at corner 4 in a clean race | 1 in 600k |

- Full-lap residuals lose time in corner 5, Lesmo and corners 7-8 (stations 795-2660) and spin at the
  Lesmo-1 exit: the normal controller already drifts at 15-30 deg body slip in every corner, so a slightly
  later throttle or faster entry tips it over, and ~20-30 % crashed exploration laps teach the policy to be
  slow everywhere. Restricting the policy to the hairpin, main straight and corners 3-4 removed every
  crash and let it learn: training laps 103.12 s vs 103.28 s.
- sac4 `actor_300000` vs normal, paired races (`rl_compare.py`, same noise seeds): clean 315.03 vs 315.45 s
  (6/6 faster), micro noise 315.34 vs 315.54 s, 0 crashes. Hand-brake taps (`runs/rl/sac4/tap300k.json`):
  6 ticks at stations 496/690/874/2737 0/8 crashes; 8 ticks at corner 4 (690) survives 2/2 where the normal
  controller crashes 2/2. The built folder `competition_code_rl` races 314.95-315.05 s clean and
  315.25-315.35 s with micro noise (4 + 4 races, 0 crashes) through its own `submission.py`.
- Where the gain comes from (12-race section means): the safe line's normal controller is ~0.15 s/lap slower than
  the fast line's (corners 4 and 5, where the safe line has its clearance bumps). sac4 recovers part of that and
  gains a real ~0.03 s/lap at corner 3 and 0.02-0.04 s/lap in the hairpin section against both normal
  controllers. No policy gains in corner 4 itself.
- Fast line: transferring sac4 with its mask cut at corner 3 gave -0.28 s clean but one micro-noise spin at
  corner 4 (entry 0.16 m/s faster, 0.18 m off line); cut at station 500 it kept no gain under noise. Training on
  the fast line itself (sac8) learned to hand corner 4 over in a state the normal controller handles (peak slip
  there 23-24 deg vs 23 normal). Tap test (2 seeds): 4-tick tap at corner 4 crashes 1/2 for both normal and
  sac8; a 6-tick tap at corner 3 crashes 1/2 with sac8 (0/2 normal), always at corner 4 (~station 700).
- Fence check: at the hairpin approach (stations 2702-2740) the line runs only 1.35-1.4 m (car centre) from
  the left fence. sac4 and sac8 move the car away from it (closest 1.30-1.37 m vs 1.22 m normal); sac6 moves it
  toward it and brushed it once in a clean race. `rl_compare.py` prints this "centre-to-fence in tight zones"
  for every candidate.
- Fast line, corner 4 is the limit: sac9 (trained with random hand-brake taps upstream) got robust to taps at
  corner 3 and the hairpin, but a 4-tick tap at corner 4 crashed it 3/3 (normal fast controller 1/3), and its
  900k checkpoint crashed one clean race there. The policy's extra speed through corner 3 uses up corner 4's
  small margin. The A_apex line (`runs/lines/a_apex.npz`: fast line + the safe line's corner-4 bump only, normal
  controller 315.29 s) keeps that margin: sac10 300k is 314.77 s clean (6/6 faster than normal, 315.23 s),
  0/12 crashes, closest to the hairpin fence 1.36 m (normal 1.22 m); taps (3 seeds each) 4-tick at corners 4
  and 5 and 6-tick at corner 3 0/9 crashes, 6-tick at corner 4 1/3 (normal 0/3). Later checkpoints got slower
  (400k 314.88 s, 500k 315.10 s) and 500k moved the car 0.37 m toward the left fence at the hairpin approach
  (station 2722, 0.98 m centre-to-fence), the same spot where sac6 brushed it.
- Fence guard (controller `rl_fence_min`, default 0 = off): the policy's reference shift may not bring the
  reference closer than `rl_fence_min` m to either fence over the next `rl_fence_look` (20) stations; where
  the line itself is closer (hairpin approach), the policy cannot shift toward that fence at all.
- Launch gate (controller `rl_start_idx`, default 300): training never lets the policy drive the standing start
  (the env drives from rest to station 300 with the normal controller), but a submission used to run it from
  the first tick. Usually harmless (start -> station 418 in 22.525 s with or without the policy), but some
  checkpoints lost up to 0.7 s there (sac11 300k: one clean race 315.85 s, all of it in the lap-0 launch).
  Now the policy stays off after any start or respawn until the car passes station 300 above 20 m/s.
  `make_rl_submission.py --set '{"rl_fence_min": 1.5}'` adds controller params to a folder.
- Candidate folders (built by `make_rl_submission.py`, not yet submitted): `competition_code_rl` = safe line +
  sac4 300k (folder races 314.95-315.05 s clean, 315.25-315.35 s micro, 0/8 crashes; taps 0/10);
  `competition_code_fast_rl` = fast line + sac8 500k (folder races 314.65-314.8 s clean, 314.85-314.95 s micro,
  0/8 crashes; corner-4 tap robustness like the normal fast version, see above); `competition_code_apex_rl` =
  A_apex line + sac10 300k + fence guard 1.5 m (folder races before the launch gate: 314.75-314.85 s clean,
  314.95-315.15 s micro, 0/8 crashes; for a line no folder uses, the builder copies `competition_code_safe`, whose
  controller params are identical to the fast folder's, and swaps in the line).
- Policy races took ~3x the wall time because of numpy BLAS threads on a loaded machine (the official runner's
  limit is in sim time, so this never mattered for the result). With `OMP_NUM_THREADS=1
  OPENBLAS_NUM_THREADS=1` a policy race takes ~22 s like a normal one.
- `roar_racing/folder_batch.py --dirs <folders> --micro N [--clean M] --out runs/rl/reliab/rX` races submission
  folders through their own `submission.py` on all sims in parallel (paired seeds, interleaved, one BLAS thread),
  and prints races / crashes (station, lap) / mean time per folder.
- `competition_code_apex_rl_l10` = `competition_code_apex_rl` with the 0.1 m Lesmo-1 bump (now soup14, see below;
  with sac13 250k it was +0.125 s paired: 314.75-314.80 s clean, 314.96 s micro)
  (`runs/lines/a_apex_l10.npz`, see below), built with `make_rl_submission.py ... --line runs/lines/a_apex_l10.npz`.

### Checkpoint selection through the submission folders (2026-11-30)

Every checkpoint from 200k of sac8/sac9 (fast line) and sac10/sac11 (A_apex) was built as a submission folder
(`runs/rl/cand/`, launch gate + fence guard 1.5 m) and raced with `folder_batch.py`: 2 clean + 12 micro each
(336 races, 0 crashes), then the top six 4 clean + 30 micro more (0 crashes in 288). Paired micro-noise means
vs sac8 500k (the `competition_code_fast_rl` policy):

| checkpoint | line | clean | micro (n 42) | paired vs sac8 500k | corner-4 taps (4/6 ticks at 690, 3 seeds each) |
|---|---|---|---|---|---|
| sac9 1000k | fast | 314.60 s | 314.935 s | -0.067 +- 0.018 s | (earlier: 4-tick 3/3 crashes) |
| **sac10 200k** | **A_apex** | **314.70 s** | **314.949 s** | **-0.052 +- 0.017 s** | **0/6 crashes** |
| sac9 800k | fast | 314.65 s | 314.956 s | -0.045 s | |
| sac9 600k | fast | 314.68 s | 314.970 s | -0.031 s | 5/6 crashes |
| sac8 500k | fast | 314.69 s | 315.001 s | 0 | 5/6 crashes |
| sac10 300k | A_apex | 314.75 s | 315.111 s | +0.110 s | 0/6 crashes |

sac10 200k is as fast as the best fast-line policies and keeps the A_apex corner-4 margin: the fast-line
policies crash when corner 4 is disturbed, sac10 200k barely notices a 4-tick tap (314.9-315.0 s).

Fine-tuning beats retraining: sac13 = sac10 `ckpt_200000.zip` resumed with a 10x lower learning rate
(`rl_train.py --resume ... --resume-lr 3e-5 --learning-starts 15000`, fresh data first because the 200k
buffer was not saved), checkpoints every 50k. Every checkpoint beat sac10 200k (paired micro, 42 races each,
0 crashes in 288): 250k -0.085 +- 0.011 s (clean 314.56 s), 300k -0.088 s, 400k -0.055 s, 450k -0.043 s
(clean 314.51 s), 500k -0.051 s. sac12 (sac10 settings, seed 2) peaked at 315.12 s micro: seeds vary more than
fine-tuning gains. Corner-4 taps (4/6 ticks at 690): sac13 250k/300k/450k 0/18 crashes.
**`competition_code_apex_rl` now holds sac13 250k**: folder races 314.55-314.70 s clean, 314.83 s micro
(0 crashes in 71 clean + micro races and 9 corner-4 taps). Earlier builds (sac10 300k, sac10 200k) are in
`runs/rl/folder_backups/`. A 6-tick tap at corner 5 (874) crashes every A_apex policy 3/3 (the line has no
corner-5 bump; the policy does not act there); the safe line's corner-5 bump on A_apex (`bump_line.py
--bumps '[[894, 26, 0.3]]'`, speeds kept) survives it 3/3 but costs ~0.25 s/race (corner 5 is grip-limited,
so keeping the speed profile does not help there). No noisy race has crashed at corner 5. Reliability of the earlier folders (`folder_batch.py`):
apex_rl (sac10 300k), apex_rl_l10, fast_rl and rl each 0 crashes in 117 micro-noise and 60 stress-noise
(0.01/0.03) races.

### Weight averaging ("soup") of fine-tune checkpoints (2026-11-30 evening)

sac14 = a second fine-tune (sac13 `ckpt_250000.zip` + its saved buffer, `--resume-lr 1e-5`). Its single
checkpoints were a wash against sac13 250k (micro -0.06/-0.07 s but clean one 0.05 s tick slower). The
element-wise mean of the sac14 350k/400k/450k actor weights (`runs/rl/soup14/actor_soup.npz`, README there)
is better than any single checkpoint:

| policy (folder, fence guard 1.5 m) | clean | micro (n 42) | paired vs sac13 250k | corner-4 taps |
|---|---|---|---|---|
| **soup14 = mean(sac14 350k, 400k, 450k)** | **314.50 x4, 314.55 x2** | **314.776 s** | **-0.095 +- 0.014 s** | **0/6** |
| sac14 400k | 314.55-314.65 | 314.798 s | -0.074 +- 0.023 s | 0/3 |
| sac14 350k | 314.60-314.65 | 314.813 s | -0.058 +- 0.013 s | 0/3 |
| sac13 250k (previous entry) | 314.50-314.65 | 314.871 s | 0 | 0/9 |

What did not improve on soup14 (paired micro vs soup14): more sac14 checkpoints in the mean (300k-450k)
+0.000 s; adding sac13 checkpoints +0.012 / +0.058 s; sac15 (sac14's recipe with another seed; `rl_train.py`
now applies `--seed` on resume) single checkpoints +0.000 to +0.058 s, its soup +0.021 s, sac14+sac15 soup
+0.014 s (n 42); sac17 (sac14's recipe started from the soup14 actor, `rl_train.py --init-actor`) soup +0.054 s.
sac16 widened the mask to `[[1872, 795]]` (adds corner 7): 0 crashes but every checkpoint 0.35-0.45 s/race
slower (+0.21-0.25 s in the new section 1872-2660 and +0.15-0.18 s in 418-602), like corner 5 in sac5: the
residual only pays from the hairpin to corner 4.
sac18 tested whether a *separate* corner-7 specialist could win there (fresh network, sac4 recipe, mask
`[[1872, 2660]]` only, normal controller elsewhere, 500k steps): paired vs the normal controller on A_apex
(6 clean + 6 micro per checkpoint) +0.41/+0.19/+0.33/+1.14/+0.12 s clean at 100k-500k, 6 training crashes, training
laps 103.19-103.30 s vs 103.11 s. No policy beats the normal controller in 795-2660 (corner 5: sac5; corner 7:
sac16, sac18), so a hierarchical / switching policy has nothing to switch to: the station mask already is the
best switch.

**`competition_code_apex_rl` and `competition_code_apex_rl_l10` now hold soup14** (sac13 250k builds in
`runs/rl/folder_backups/*_sac13_250k`). Reliability of the actual folders (`runs/rl/reliab/rs_micro`,
`rs_stress`, paired seeds): apex_rl clean 314.50-314.65 s, 60 micro 314.788 s, 40 stress 320.518 s, 0/104
crashes; apex_rl_l10 0/104 crashes, +0.107 +- 0.013 s micro / +0.121 s stress for the Lesmo bump.

## Reverse gear: launch tick and reverse braking (2026-12-02)

The rules only say the unmodified runner is used; the control dict has a `reverse` field. No past winner's
race code sets it (summer 2026, spring 2026, fall 2025, summer 2025, 2024 and 2023 winners all send
`reverse: 0`; the only `reverse = 1` in their repos is the starter kit's manual-driving `waypoint_collect.py`).
Using it exploits CARLA drivetrain behaviour, so we asked the organisers. **Ruling (2026-12-03): reverse is
allowed**, so the entry keeps the launch tick (`competition_code_apex_rl`).

CARLA's Model 3 (`get_physics_control()`): one forward gear (ratio 2.0, final 4.0), `gear_switch_time` 0.5 s,
clutch strength 10, motor moment of inertia 1.0, `max_rpm` 15000, brake torque 1500 Nm/wheel, tyre friction 3.5.

- **Launch tick (all our entries):** `launch_reverse_ticks = 1` sends `reverse=1` for one tick at rest, which
  engages the gear at once: the car moves at 0.35 s instead of 1.55 s. Cost of dropping it, measured with
  `ROAR_Competition/competition_code_apex_rl_norev/` (same folder, `"launch_reverse_ticks": 0`): 315.05-315.15 s
  clean, +0.70 s (se 0.017, n 30) paired with tiny noise, +0.66 s with standard noise, 0 crashes in 63 races.
- **Reverse braking** (`roar_racing/reverse_probe.py`): `reverse=1` while rolling forward brakes at ~25-28 m/s2
  from the first tick (normal brake ~14-17 m/s2 with 0.2 s lag); with the brake held, a single reverse tick
  locks the driven wheels and the car slides at ~27 m/s2 until the brake is released. After release the clutch
  has to spin the heavy motor back up: the car keeps braking for ~1 s and loses another ~9-13 m/s from 50-56 m/s,
  and the rear grip is gone meanwhile (body slip -10 deg at turn-in, Lesmo/corner-5 crashes).
- Most braking on this track happens in curves (hairpin approach a_lat ~11, corner 7 ~27 m/s2); with reverse
  allowed only where the profile's a_lat < 8 m/s2 the speed-profile gain is ~0.07-0.14 s/lap. Controller
  option `rev_brake` (lock + hold, unlock ticks, slip / a_lat gates) with `retime.py` `"rev": {"decel", "alat_max",
  "tail", "ranges": [[lo, hi, decel]]}` (writes `rev_floor` / `rev_lock`): per-zone races without RL gave
  corner 3 / corner 5 at most -0.2 s clean (Lesmo and hairpin lose 0.3-1.2 s); in the full entry (soup14 RL)
  every zone loses (+0.07 to +0.26 s paired). **Not used**: the best reverse version is the launch tick only.

## Thin-margin spots shared by every entry (2026-11-30)

A clean race of `competition_code_rl` crashed at the Lesmo-1 pinch with the normal controller driving (the
policy is off there). Every logged race (400+, all lines, with or without RL) passes two places with only
centimetres to spare, both on the left fence:
- Lesmo 1, station ~1399: between its two right-hand apexes (1376, 1420) the line swings out to 1.46 m
  (car centre) from the left fence at 56 m/s with 10-16 deg body slip; a front corner of the car passes within
  a few cm. Same geometry on the fast, safe and A_apex lines, outside every RL mask.
- Hairpin approach, stations 2702-2740 (straight braking zone from 61 m/s): line 1.35 m from the left fence; the
  normal controller drifts 0.13-0.28 m toward it (one micro-noise brush). The RL policies (sac4/8/10) keep
  1.34-1.44 m there; this only threatens the non-RL entries.
Micro-noise crash rate of the plain safe line: 2/15 today + 0/60 on 2026-11-26 (corner-4 spin, hairpin brush).
Clean races are often bit-identical to those of 2026-11-26 for the whole race, so nothing in the stack changed:
the sim's nondeterminism is a random divergence event, and the tails are real.

`roar_racing/bump_line.py` moves a line sideways at chosen stations and keeps its speed profile (retiming
lowers targets the car cannot reach anyway at full throttle and costs ~3x more):

| safe line, normal controller | clean | Lesmo section / lap | Lesmo corner clearance mean / worst |
|---|---|---|---|
| base | 315.41-315.45 s | 19.267 s | +0.02 / -0.02 m |
| Lesmo bump 0.1 m (`[[1400, 20, -0.1]]`) | +0.1 s | +0.02-0.04 s | +0.10 / +0.06 m |
| Lesmo bump 0.15 m | +0.18 s | +0.05 s | +0.14 / +0.10 m |
| retimed Lesmo bump 0.1 m | +0.45 s | +0.11 s | +0.11 / +0.06 m |
| hairpin bump 0.15 m (`[[2720, 30, -0.15]]`) | +0.1 s (noisy) | | hairpin approach +0.24 vs +0.15 m |

(Corner clearance uses the fence arrays and a nominal 2.4 x 0.95 m half-box, so it reads high in absolute
terms: the crash race measured -0.06 m. Compare variants with it, not with zero.) A_apex + sac10 300k on the
A_apex line with the 0.1 m Lesmo bump: 314.96 s clean, 315.23 s micro (n 4), still -0.35 / -0.19 s vs normal,
Lesmo clearance +0.12 / +0.08 m.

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
