"""Headless evaluation using the OFFICIAL evaluate_solution() from competition_runner.py.

    python roar_racing/evaluate.py [--host 127.0.0.1] [--port 2000] [--params p.json]
                                   [--log runs/xyz.npz] [--viz] [--max-seconds 600]

Logs per-step telemetry (pos, yaw, speed, controls, target speed, cross-track error,
collisions) so laps can be analysed offline (see analyze.py).
"""
import argparse
import asyncio
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COMP = os.path.join(os.path.dirname(HERE), "ROAR_Competition", "competition_code_fast")
OFFICIAL_COMP = COMP
if "--comp-dir" in sys.argv:   # run another submission folder (e.g. a reference entry)
    COMP = os.path.abspath(sys.argv[sys.argv.index("--comp-dir") + 1])
    sys.path.insert(0, OFFICIAL_COMP)   # official runner / infrastructure
sys.path.insert(0, COMP)

import carla  # noqa: E402
import roar_py_carla  # noqa: E402
import competition_runner  # noqa: E402  (official, unmodified)
from submission import RoarCompetitionSolution  # noqa: E402


def make_logged_solution(log, param_overrides):
    class LoggedSolution(RoarCompetitionSolution):
        async def initialize(self):
            await super().initialize()
            line_file = param_overrides.get("_line")
            brake_residual = param_overrides.get("_brake_residual")
            accel_cfg = param_overrides.get("_accel_residual")
            rl_pol = param_overrides.get("_rl_policy")          # .npz of an exported SAC actor (rl_train.py)
            if line_file or brake_residual or accel_cfg is not None or rl_pol:
                params = self.controller.p
                own = any(k.startswith("rev_") for k in param_overrides)   # params only roar_racing/controller has
                if brake_residual or accel_cfg is not None or rl_pol or own:
                    from controller import RacingController
                    if rl_pol or own:                           # the submission's params class predates rl_*/rev_*
                        from controller import ControllerParams as _CP
                        params = _CP()
                        for _f, _v in vars(self.controller.p).items():
                            setattr(params, _f, _v)
                else:
                    from racing_controller import RacingController
                with np.load(line_file or os.path.join(COMP, "racing_line.npz")) as ln:
                    self.controller = RacingController(ln["line"], ln["v"], ln["kappa"], params,
                                                       ell_scale=ln["ell_scale"] if "ell_scale" in ln.files else None,
                                           env_scale=ln["env_scale"] if "env_scale" in ln.files else None)
                    for _k in ("ff_scale", "fb_scale", "ell_exp", "bk_scale", "w_r", "w_e1", "w_e2", "rev_floor", "rev_lock"):
                        if _k in ln.files:
                            setattr(self.controller, _k, ln[_k])
                    if rl_pol:
                        from controller import NumpyPolicy
                        self.controller.alpha = ln["alpha"]
                        self.controller.fence_l, self.controller.fence_r = ln["fence_left"], ln["fence_right"]
                        self.controller.rl_policy = NumpyPolicy(rl_pol)
                        if param_overrides.get("_rl_mask"):        # [[lo, hi], ...] stations where RL acts
                            from controller import station_mask
                            self.controller.rl_mask = station_mask(len(ln["line"]), param_overrides["_rl_mask"])
                    if brake_residual:
                        from retime import speed_offset_array
                        self.controller.brake_residual = speed_offset_array(ln["center"], brake_residual)
                    if accel_cfg is not None:
                        from accel_residual import AccelResidual
                        self.controller.accel_residual = AccelResidual(ln["center"], accel_cfg)
                loc = self.location_sensor.get_last_gym_observation()
                self.controller.localize(np.asarray(loc[:2]))
            for k, v in param_overrides.items():
                if not k.startswith("_"):
                    setattr(self.controller.p, k, v)

        async def step(self):
            ns = param_overrides.get("_noise") or {}
            kick = param_overrides.get("_kick")
            if ns or kick:
                # robustness test: perturb the applied action (after the controller computed it)
                if not hasattr(self, "_rng"):
                    self._rng = np.random.default_rng(int(ns.get("seed", 0)))
                    # disturbance test: add kick["steer"] for kick["ticks"] ticks once the car reaches station
                    # kick["idx"] on each lap listed in kick["laps"] (lap 0 = first lap)
                    self._k_lap, self._k_prev, self._k_left, self._k_done = 0, -1, 0, set()
                orig_apply = self.vehicle.apply_action

                async def noisy_apply(ctrl):
                    c2 = dict(ctrl)
                    ds = 0.0
                    if kick:
                        idx = int((getattr(self, "last_info", None) or {}).get("idx", -1))
                        if idx >= 0:
                            if self._k_prev - idx > 1000:
                                self._k_lap += 1
                            self._k_prev = idx
                            if (self._k_lap in kick.get("laps", [0, 1, 2]) and self._k_lap not in self._k_done
                                    and 0 <= idx - kick["idx"] < 20):
                                self._k_done.add(self._k_lap)
                                self._k_left = int(kick.get("ticks", 3))
                        if self._k_left > 0:
                            self._k_left -= 1
                            ds = float(kick.get("steer", 0.0))
                            if kick.get("hb"):     # hand-brake tap: rear wheels lock -> induced oversteer
                                c2["hand_brake"] = 1.0
                    c2["steer"] = float(np.clip(c2["steer"] + ds + self._rng.normal(0, ns.get("steer", 0.0)), -1, 1))
                    c2["throttle"] = float(np.clip(c2["throttle"] + self._rng.normal(0, ns.get("throttle", 0.0)), 0, 1))
                    return await orig_apply(c2)
                self.vehicle.apply_action = noisy_apply
                try:
                    control = await super().step()
                finally:
                    self.vehicle.apply_action = orig_apply
            else:
                sent = {}
                orig_apply = self.vehicle.apply_action

                async def capture_apply(ctrl):
                    sent.update(ctrl)
                    return await orig_apply(ctrl)
                self.vehicle.apply_action = capture_apply
                try:
                    control = await super().step()
                finally:
                    self.vehicle.apply_action = orig_apply
                control = control or sent
            loc = self.location_sensor.get_last_gym_observation()
            rpy = self.rpy_sensor.get_last_gym_observation()
            vel = self.velocity_sensor.get_last_gym_observation()
            col = self.collision_sensor.get_last_observation()
            info = getattr(self, "last_info", None) or {}
            log.append([loc[0], loc[1], loc[2], rpy[2], float(np.linalg.norm(vel)),
                        control["throttle"], control["steer"], control["brake"],
                        info.get("v_tgt", np.nan), info.get("cte", np.nan), info.get("idx", -1),
                        float(np.linalg.norm(col.impulse_normal)) if col is not None else 0.0,
                        info.get("a_req", np.nan), info.get("a_des", np.nan), info.get("beta", np.nan),
                        info.get("a_meas", np.nan), info.get("a_residual", np.nan),
                        info.get("a_pre_limits", np.nan), info.get("v_env", np.nan)])
            return control
    return LoggedSolution


COLS = ["x", "y", "z", "yaw", "speed", "throttle", "steer", "brake", "v_tgt", "cte", "idx", "collision",
        "a_req", "a_des", "beta", "a_meas", "a_residual", "a_pre_limits", "v_env"]


async def evaluate_no_camera(world, solution_constructor, max_seconds, log_cb=None, abort_on_respawn=False):
    """Line-by-line copy of competition_runner.evaluate_solution, except the camera is
    optional (the sim runs with -nullrhi, where cameras never deliver frames).
    Uses the OFFICIAL RoarCompetitionRule unchanged."""
    import roar_py_interface
    waypoints = world.maneuverable_waypoints
    vehicle = world.spawn_vehicle("vehicle.tesla.model3",
                                  waypoints[0].location + np.array([0, 0, 1]),
                                  waypoints[0].roll_pitch_yaw, True)
    assert vehicle is not None
    location_sensor = vehicle.attach_location_in_world_sensor()
    velocity_sensor = vehicle.attach_velocimeter_sensor()
    rpy_sensor = vehicle.attach_roll_pitch_yaw_sensor()
    occupancy_map_sensor = vehicle.attach_occupancy_map_sensor(50, 50, 2.0, 2.0)
    collision_sensor = vehicle.attach_collision_sensor(np.zeros(3), np.zeros(3))
    solution = solution_constructor(waypoints, competition_runner.RoarCompetitionAgentWrapper(vehicle),
                                    None, location_sensor, velocity_sensor, rpy_sensor,
                                    occupancy_map_sensor, collision_sensor)
    rule = competition_runner.RoarCompetitionRule(waypoints * 3, vehicle, world)  # 3 laps
    for _ in range(20):
        await world.step()
    rule.initialize_race()
    start_time = world.last_tick_elapsed_seconds
    await vehicle.receive_observation()
    await solution.initialize()
    n_respawn = 0
    while True:
        current_time = world.last_tick_elapsed_seconds
        if current_time - start_time > max_seconds:
            vehicle.close()
            return None, n_respawn
        await vehicle.receive_observation()
        await rule.tick()
        collision_impulse_norm = np.linalg.norm(collision_sensor.get_last_observation().impulse_normal)
        if collision_impulse_norm > 100.0:
            print(f"major collision of tensity {collision_impulse_norm}")
            n_respawn += 1
            if abort_on_respawn:
                vehicle.close()
                return None, n_respawn
            await rule.respawn()
        if rule.lap_finished():
            break
        await solution.step()
        if log_cb is not None:
            log_cb(rule.furthest_waypoints_index, collision_impulse_norm)
        await world.step()
    end_time = world.last_tick_elapsed_seconds
    vehicle.close()
    return {"elapsed_time": end_time - start_time}, n_respawn


async def run(args):
    import contextlib, io
    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)
    inst = roar_py_carla.RoarPyCarlaInstance(client)
    world = inst.world
    world.set_control_steps(0.05, 0.005)
    world.set_asynchronous(False)
    # a fresh client of a synchronous server sees an empty actor list until it ticks, so tick first:
    # otherwise cars left behind by a killed race/trainer survive the cleanup and get rammed
    for _ in range(2):
        await world.step()
    inst.clean_actors_not_registered()
    overrides = args.overrides if getattr(args, "overrides", None) is not None else (
        json.load(open(args.params)) if args.params else {})
    log = []
    progress = []
    t0 = time.time()
    if args.official:
        res = await competition_runner.evaluate_solution(
            world, make_logged_solution(log, overrides),
            max_seconds=args.max_seconds, enable_visualization=args.viz)
        n_respawn = -1
    else:
        quiet = contextlib.redirect_stdout(io.StringIO()) if not args.verbose else contextlib.nullcontext()
        with quiet:
            res, n_respawn = await evaluate_no_camera(
                world, make_logged_solution(log, overrides), args.max_seconds,
                log_cb=lambda i, c: progress.append(i), abort_on_respawn=args.abort_on_respawn)
    wall = time.time() - t0
    arr = np.array(log)
    n_col = int(np.sum(arr[:, COLS.index("collision")] > 100.0)) if len(arr) else 0
    out = dict(elapsed=None if res is None else round(res["elapsed_time"], 3), wall=round(wall, 1),
               steps=len(arr), respawns=n_respawn, collision_steps=n_col,
               max_abs_cte=round(float(np.nanmax(np.abs(arr[:, COLS.index("cte")]))), 3) if len(arr) else None,
               progress=int(progress[-1]) if progress else 0)
    try:  # min fence clearance of the car centre (contact at ~1.08 m), skipping the first 3 s
        lf = overrides.get("_line") or os.path.join(OFFICIAL_COMP, "racing_line.npz")
        ln = np.load(lf)
        idx = arr[60:, COLS.index("idx")].astype(int)
        pos = arr[60:, :2]
        if np.any(idx < 0):   # foreign controller: nearest centreline station
            from scipy.spatial import cKDTree
            idx = cKDTree(ln["center"]).query(pos)[1]
        lat = np.einsum("ij,ij->i", pos - ln["center"][idx], ln["normals"][idx])
        out["min_clear"] = round(float(np.min(np.minimum(ln["fence_left"][idx] - lat, lat - ln["fence_right"][idx]))), 3)
    except Exception as e:
        out["min_clear"] = None
    print("RESULT", json.dumps(out))
    if args.log:
        os.makedirs(os.path.dirname(os.path.abspath(args.log)), exist_ok=True)
        np.savez(args.log, data=arr, cols=np.array(COLS), result=json.dumps(out),
                 overrides=json.dumps(overrides), progress=np.array(progress))
    try:
        inst.clean_actors_not_registered()
    except Exception:
        pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--params", default=None)
    ap.add_argument("--log", default=None)
    ap.add_argument("--viz", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=600)
    ap.add_argument("--official", action="store_true",
                    help="use the official evaluate_solution (needs a rendering sim for the camera)")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--abort-on-respawn", action="store_true")
    ap.add_argument("--comp-dir", default=None, help="alternative submission folder (parsed at import)")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
