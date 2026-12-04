"""Gymnasium environment for learning a residual on top of the racing controller (RL).

One env = one CARLA server. The car drives continuous flying laps with the normal controller
(same line, params and code as the submission); every tick the policy picks 3 numbers in [-1, 1]
that the controller turns into a reference shift, a target-speed scale and a throttle-cap scale
(ControllerParams.rl_*, RacingController._rl_step). No teleports while driving, so what is
learned is what the race sees.

Reward per tick = reward_scale * (base_time(s_new) - base_time(s_old) - dt): the time the NORMAL
controller needs for the distance just covered, minus the time it actually took (+ = faster than
normal). A collision (impulse > 100, the official respawn threshold) or a spin ends the episode with
-crash_penalty and respawns the car at the start like the official runner; the normal controller then
drives until station `handover` before the policy takes over again. Episodes are also cut every
`episode_steps` ticks (truncation, the car keeps driving).

    python roar_racing/rl_env.py timebase LOG.npz [LOG.npz ...] --line LINE.npz --out runs/rl/tbase.npz
    python roar_racing/rl_env.py check --port 2000 --steps 4500      # zero action = normal laps?
"""
import argparse
import asyncio
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from controller import RacingController, ControllerParams  # noqa: E402

LINE_ARRAYS = ("ff_scale", "fb_scale", "ell_exp", "bk_scale", "w_r", "w_e1", "w_e2")
SAFE_LINE = os.path.join(ROOT, "runs", "lines", "safe_a4.npz")
PARAMS = os.path.join(ROOT, "ROAR_Competition", "competition_code_fast", "controller_params.json")
TBASE = os.path.join(ROOT, "runs", "rl", "tbase_safe_a4.npz")
OBS_DIM, ACT_DIM = 31, 3


def build_controller(line_file=SAFE_LINE, params_file=PARAMS, overrides=None):
    """Exactly what submission.py builds, plus the fence arrays the RL features use."""
    ln = np.load(line_file)
    p = ControllerParams()
    for k, v in json.load(open(params_file)).items():
        if hasattr(p, k):
            setattr(p, k, v)
    for k, v in (overrides or {}).items():
        setattr(p, k, v)
    c = RacingController(ln["line"], ln["v"], ln["kappa"], p,
                         ell_scale=ln["ell_scale"] if "ell_scale" in ln.files else None,
                         env_scale=ln["env_scale"] if "env_scale" in ln.files else None)
    for k in LINE_ARRAYS:
        if k in ln.files:
            setattr(c, k, ln[k])
    c.alpha, c.fence_l, c.fence_r = ln["alpha"], ln["fence_left"], ln["fence_right"]
    return c


def arc_pos(ctrl, pos, idx):
    """Continuous arc length (m) of pos along the controller's line."""
    a = ctrl.xy[idx]
    b = ctrl.xy[(idx + 1) % ctrl.N]
    t = (b - a) / max(np.linalg.norm(b - a), 1e-6)
    return float((ctrl.s[idx] + np.dot(pos - a, t)) % ctrl.L)


class TimeBase:
    """Normal controller's flying-lap time as a function of arc length along the line."""

    def __init__(self, path=TBASE):
        d = np.load(path)
        self.s, self.t, self.L, self.T = d["s"], d["t"], float(d["L"]), float(d["T"])

    def __call__(self, s):
        return float(np.interp(s % self.L, self.s, self.t))

    def delta(self, s0, s1):
        """Normal-controller time to drive from s0 to s1 (short forward/backward step, lap wrap aware)."""
        d = self(s1) - self(s0)
        if d < -0.5 * self.T:
            d += self.T
        elif d > 0.5 * self.T:
            d -= self.T
        return d


def build_timebase(logs, line_file, out, dt=0.05):
    ctrl = build_controller(line_file)
    grid = np.r_[ctrl.s, ctrl.L]
    profiles, laps = [], []
    for f in logs:
        a = np.load(f)
        d, c = a["data"], list(a["cols"])
        idx = d[:, c.index("idx")].astype(int)
        if (d[:, c.index("collision")] > 100).any():
            continue
        s = np.array([arc_pos(ctrl, d[i, :2], idx[i]) for i in range(len(d))])
        t = np.arange(len(d)) * dt
        wraps = np.where(np.diff(s) < -0.5 * ctrl.L)[0]      # lap boundaries: s jumps L -> 0
        cross = []
        for w in wraps:                                    # exact crossing time of s = 0 (= L)
            s0, s1 = s[w] - ctrl.L, s[w + 1]
            cross.append(t[w] + dt * (-s0) / max(s1 - s0, 1e-6))
        for k in range(len(cross) - 1):                    # complete laps only (flying: start after a crossing)
            m = slice(wraps[k] + 1, wraps[k + 1] + 1)
            ss = np.r_[0.0, s[m], ctrl.L]
            tt = np.r_[cross[k], t[m], cross[k + 1]] - cross[k]
            ss = np.maximum.accumulate(ss)
            keep = np.r_[True, np.diff(ss) > 1e-6]
            profiles.append(np.interp(grid, ss[keep], tt[keep]))
            laps.append(cross[k + 1] - cross[k])
    P = np.array(profiles)
    tp = P.mean(axis=0)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, s=grid, t=tp, L=ctrl.L, T=tp[-1], spread=P.std(axis=0), n=len(P))
    print(f"{len(P)} flying laps: {np.mean(laps):.3f} +- {np.std(laps):.3f} s, profile std max "
          f"{P.std(axis=0).max():.3f} s -> {out}")


try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:      # the timebase tool does not need gymnasium
    gym = None


class RacingResidualEnv(gym.Env if gym else object):
    metadata = {"render_modes": []}

    def __init__(self, port=2000, line_file=SAFE_LINE, params_file=PARAMS, timebase=TBASE,
                 episode_steps=1000, crash_penalty=300.0, reward_scale=100.0, handover=300,
                 overrides=None, log_dir=None, rl_mask=None, disturb=None):
        self.port, self.line_file, self.params_file = port, line_file, params_file
        self.overrides, self.rl_mask = overrides, rl_mask
        # optional training disturbances: {"p": per-lap probability of a hand-brake tap, "ticks": [lo, hi],
        # "ranges": [[lo, hi], ...] stations of the tap, "noise": action noise std on steer and throttle}
        self.disturb = disturb
        self.rng = np.random.default_rng(port)
        self.kick, self.kick_left, self.kicked_lap = None, 0, False
        self.tb = TimeBase(timebase)
        self.episode_steps, self.crash_penalty, self.reward_scale = episode_steps, crash_penalty, reward_scale
        self.handover = handover
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (ACT_DIM,), np.float32)
        self.loop = asyncio.new_event_loop()
        self.world = None
        self.need_respawn = True
        self.log = open(os.path.join(log_dir, f"laps_{port}.jsonl"), "a") if log_dir else None
        self.n_crash = 0
        self.total_steps = 0

    # ---------------------------------------------------------------- sim plumbing
    def _ensure_sim(self):
        """Relaunch this port's server if its process is gone (UE4 sometimes dies on a GC assertion);
        otherwise every env of the SubprocVecEnv waits on this one forever."""
        import subprocess
        pat = f"CarlaUE4[.]exe.*-carla-rpc-port={self.port} "
        if subprocess.run(["pgrep", "-f", pat], capture_output=True).returncode == 0:
            return
        print(f"[env {self.port}] sim process gone: relaunching", flush=True)
        os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
        subprocess.Popen([os.path.join(ROOT, "start_sim.sh"), str(self.port)],
                         stdout=open(os.path.join(ROOT, "logs", f"sim_{self.port}.log"), "w"),
                         stderr=subprocess.STDOUT, start_new_session=True)   # survives the trainer
        time.sleep(60)

    def _run(self, coro):
        return self.loop.run_until_complete(coro)

    async def _connect(self):
        import carla
        import roar_py_carla
        client = carla.Client("127.0.0.1", self.port)
        client.set_timeout(60.0)
        self.inst = roar_py_carla.RoarPyCarlaInstance(client)
        self.world = self.inst.world
        self.world.set_control_steps(0.05, 0.005)
        self.world.set_asynchronous(False)
        # a fresh client of a synchronous server sees an empty actor list until it ticks: tick, then clean,
        # or cars left by a killed trainer stay parked on the track and get rammed at full speed
        for _ in range(2):
            await self.world.step()
        self.inst.clean_actors_not_registered()
        wp = self.world.maneuverable_waypoints
        self.spawn = (wp[0].location + np.array([0, 0, 1]), wp[0].roll_pitch_yaw)
        self.veh = self.world.spawn_vehicle("vehicle.tesla.model3", self.spawn[0], self.spawn[1], True)
        assert self.veh is not None, "spawn failed"
        self.loc_s = self.veh.attach_location_in_world_sensor()
        self.vel_s = self.veh.attach_velocimeter_sensor()
        self.rpy_s = self.veh.attach_roll_pitch_yaw_sensor()
        self.col_s = self.veh.attach_collision_sensor(np.zeros(3), np.zeros(3))
        for _ in range(20):
            await self.world.step()
        await self.veh.receive_observation()

    def _state(self):
        loc = np.asarray(self.loc_s.get_last_gym_observation())
        vel = np.asarray(self.vel_s.get_last_gym_observation())
        yaw = float(self.rpy_s.get_last_gym_observation()[2])
        col = self.col_s.get_last_observation()
        imp = float(np.linalg.norm(col.impulse_normal)) if col is not None else 0.0
        return loc[:2], yaw, float(np.linalg.norm(vel)), vel[:2], imp

    async def _tick(self, thr, steer, brk, info):
        await self.veh.apply_action(dict(throttle=thr, steer=steer, brake=brk,
                                         hand_brake=float(info.get("hand_brake", 0)),
                                         reverse=int(info.get("reverse", 0)), target_gear=0))
        await self.world.step()
        await self.veh.receive_observation()

    async def _respawn(self):
        """Back to the start at rest (like the official runner), normal controller drives to `handover`."""
        self.veh.set_transform(self.spawn[0], self.spawn[1])
        self.veh.set_linear_3d_velocity(np.zeros(3))
        self.veh.set_angular_velocity(np.zeros(3))
        for _ in range(20):
            await self.world.step()
        await self.veh.receive_observation()
        self.ctrl = build_controller(self.line_file, self.params_file, self.overrides)
        if self.rl_mask is not None:            # per-station array, or [[lo, hi], ...] station ranges
            m = np.asarray(self.rl_mask, dtype=float)
            if m.ndim == 2:
                from controller import station_mask
                m = station_mask(self.ctrl.N, self.rl_mask)
            self.ctrl.rl_mask = m
        pos, yaw, speed, vel, _ = self._state()
        self.ctrl.localize(pos)
        for _ in range(4000):
            pos, yaw, speed, vel, _ = self._state()
            thr, st, br, info = self.ctrl.step(pos, yaw, speed, vel=vel)
            await self._tick(thr, st, br, info)
            if self.handover <= self.ctrl.idx < self.handover + 200 and speed > 20:
                break
        pos, yaw, speed, vel, _ = self._state()
        self.s_prev = arc_pos(self.ctrl, pos, self.ctrl._peek_idx(pos))
        self.lap_t0 = None          # first full lap starts at the next crossing of s = 0
        self.lap_t = 0.0
        self.kicked_lap = False
        self._plan_kick()

    def _plan_kick(self):
        """Maybe schedule one hand-brake tap at a random station of disturb['ranges'] for the coming lap."""
        self.kick, self.kick_left = None, 0
        d = self.disturb
        if not d or self.rng.random() >= d.get("p", 0.5):
            return
        rs = d.get("ranges", [[2620, 2807], [0, 520]])
        lens = np.array([(hi - lo) % self.ctrl.N for lo, hi in rs], dtype=float)
        j = int(self.rng.choice(len(rs), p=lens / lens.sum()))
        lo, tk = rs[j][0], d.get("ticks", [2, 6])
        self.kick = dict(idx=int((lo + self.rng.integers(0, int(lens[j]) + 1)) % self.ctrl.N),
                         ticks=int(self.rng.integers(tk[0], tk[1] + 1)))

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed) if gym else None
        for attempt in range(120):              # the sim may have died (UE4 crashes after 1-2 h): wait for it
            try:
                if self.world is None:
                    self._run(self._connect())
                    self.need_respawn = True
                if self.need_respawn:
                    self._run(self._respawn())
                    self.need_respawn = False
                break
            except Exception as e:              # noqa: BLE001
                print(f"[env {self.port}] reset failed ({e!r}), retry {attempt}", flush=True)
                self.world = None
                self.loop = asyncio.new_event_loop()
                self._ensure_sim()
                time.sleep(10)
        self.ep_steps = 0
        pos, yaw, speed, vel, _ = self._state()
        self.last_obs = self.ctrl.rl_features(pos, yaw, speed, vel)
        return self.last_obs, {}

    def step(self, action):
        pos, yaw, speed, vel, _ = self._state()
        self.ctrl.rl_action = np.asarray(action, dtype=float)
        thr, st, br, info = self.ctrl.step(pos, yaw, speed, vel=vel)
        if self.disturb:
            nz = self.disturb.get("noise", 0.0)
            if nz:
                st = float(np.clip(st + self.rng.normal(0.0, nz), -1.0, 1.0))
                thr = float(np.clip(thr + self.rng.normal(0.0, nz), 0.0, 1.0))
            if (self.kick is not None and self.ctrl.idx is not None
                    and 0 <= (self.ctrl.idx - self.kick["idx"]) % self.ctrl.N < 20):
                self.kick_left, self.kicked_lap, self.kick = self.kick["ticks"], True, None
            if self.kick_left > 0:
                info = dict(info, hand_brake=1.0)
                self.kick_left -= 1
        try:
            self._run(self._tick(thr, st, br, info))
        except Exception as e:                  # noqa: BLE001  sim died: end the episode, reset() reconnects
            print(f"[env {self.port}] sim error {e!r}", flush=True)
            self.world = None
            self.loop = asyncio.new_event_loop()
            return self.last_obs, 0.0, False, True, {"sim_error": repr(e)}
        self.ep_steps += 1
        self.total_steps += 1
        pos, yaw, speed, vel, imp = self._state()
        idx = self.ctrl._peek_idx(pos)
        s = arc_pos(self.ctrl, pos, idx)
        dtb = self.tb.delta(self.s_prev, s)
        reward = self.reward_scale * (dtb - 0.05)
        out = {"dt_base": dtb}
        # lap bookkeeping: crossing s = 0
        if self.s_prev - s > 0.5 * self.tb.L:
            if self.lap_t0 is not None:
                lap = self.lap_t + 0.05 * (self.tb.L - self.s_prev) / max(self.tb.L - self.s_prev + s, 1e-6)
                if not self.kicked_lap:          # training stats: undisturbed laps only
                    out["lap_time"] = lap
                if self.log:
                    self.log.write(json.dumps(dict(t=time.time(), lap=round(lap, 3), steps=self.total_steps,
                                                   crashes=self.n_crash, kicked=self.kicked_lap)) + "\n")
                    self.log.flush()
            self.lap_t0 = True
            self.lap_t = 0.05 * s / max(self.tb.L - self.s_prev + s, 1e-6)
            self.kicked_lap = False
            self._plan_kick()
        else:
            self.lap_t += 0.05
        self.s_prev = s
        c, sn = np.cos(yaw), np.sin(yaw)
        beta = abs(np.degrees(np.arctan2(-sn * vel[0] + c * vel[1], c * vel[0] + sn * vel[1]))) if speed > 5 else 0.0
        crashed = imp > 100.0 or beta > 75.0 or speed < 3.0
        terminated = False
        if crashed:
            reward = -self.crash_penalty
            terminated = True
            self.need_respawn = True
            self.n_crash += 1
            out["crash"] = dict(idx=int(idx), impulse=imp, beta=float(beta), speed=speed)
            if self.log:
                self.log.write(json.dumps(dict(t=time.time(), crash=int(idx), imp=round(imp, 1),
                                               beta=round(float(beta), 1), steps=self.total_steps)) + "\n")
                self.log.flush()
        truncated = (not terminated) and self.ep_steps >= self.episode_steps
        obs = self.ctrl.rl_features(pos, yaw, speed, vel)
        self.last_obs = obs
        return obs, float(reward), terminated, truncated, out

    def close(self):
        if self.world is not None:
            try:
                self.veh.close()
                self.inst.clean_actors_not_registered()
            except Exception:
                pass
            self.world = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["timebase", "check"])
    ap.add_argument("logs", nargs="*")
    ap.add_argument("--line", default=SAFE_LINE)
    ap.add_argument("--out", default=TBASE)
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=4500)
    ap.add_argument("--action", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    a = ap.parse_args()
    if a.cmd == "timebase":
        logs = [g for f in a.logs for g in sorted(glob.glob(f))]
        build_timebase(logs, a.line, a.out)
        return
    env = RacingResidualEnv(port=a.port, line_file=a.line, episode_steps=10 ** 9)
    obs, _ = env.reset()
    tot, laps, t0 = 0.0, [], time.time()
    for k in range(a.steps):
        obs, r, term, trunc, info = env.step(np.array(a.action, dtype=np.float32))
        tot += r
        if "lap_time" in info:
            laps.append(info["lap_time"])
            print(f"lap {len(laps)}: {info['lap_time']:.3f} s (base {env.tb.T:.3f}), reward so far {tot:.1f}", flush=True)
        if term:
            print("crash", info.get("crash"), flush=True)
            obs, _ = env.reset()
    print(f"{a.steps} steps in {time.time() - t0:.1f} s wall; total reward {tot:.1f}; obs {np.round(obs, 2)}")
    env.close()


if __name__ == "__main__":
    main()
