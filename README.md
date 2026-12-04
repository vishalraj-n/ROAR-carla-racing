# ROAR Simulation Racing, Fall 2026 (Monza v1.1)

Our entry is **`ROAR_Competition/competition_code/submission.py`**. It is a single self-contained file: the
controller, the precomputed racing line and a small learned policy (run with numpy) are all inside it. It
reads no other file.

## How to run

1. Set up the standard ROAR competition environment as described on the competition page: the
   `roar_competition` conda environment, `carla==0.9.12` and the Monza v1.1 map.
2. Start the Monza CARLA server on port 2000.
3. Run the unmodified runner:
   ```bash
   cd ROAR_Competition/competition_code
   python competition_runner.py
   ```
   Expected output: `Solution finished in` about **314.5** seconds (3 laps, no collisions).

You can also copy `submission.py` alone into a fresh starter-kit `competition_code/` folder. It needs nothing
else.

## Assumptions

- **Runner:** the unmodified starter-kit `competition_runner.py` and `infrastructure.py`, as included here,
  with their settings: Monza v1.1, CARLA 0.9.12, synchronous mode, 0.05 s control steps, the Tesla Model 3
  spawned at the first waypoint, 3 laps, timed in simulated seconds.
- **Racing line:** precomputed offline for this map and starting point. A different map or map version needs
  a new line.
- **Sensors:** we use only the location, velocity and roll-pitch-yaw sensors, not the camera or the
  occupancy map.
- **Reverse gear:** the car sends `reverse=1` for one control tick at the standing start to engage the gear
  sooner, and never uses reverse after that. The organisers confirmed that reverse is allowed.
- **No banned calls:** `submission.py` does not call `receive_observation()` or `world.step()`.
- **Packages:** no additional packages are needed: only numpy, the Python standard library and the
  starter-kit packages. Tested with Python 3.8 and numpy 1.24.
- **Deterministic:** the controller and policy involve no randomness. Small run-to-run differences
  (about ±0.05 s) come from the simulator.
- **Tested locally:** we ran the Windows Monza build on Linux under Wine without rendering, so the camera
  could not be attached. Otherwise our evaluation follows the official runner step by step. It reproduced
  the previous winner's official time exactly (319.65 s). Our final check: 8 out of 8 races finished in
  314.45–314.55 s with no collisions.

Development code and alternative entries are in the rest of the repository. Notes are in
[DEVELOPMENT.md](DEVELOPMENT.md).
