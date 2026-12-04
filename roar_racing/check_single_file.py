"""Check that a single-file submission.py (make_single_file.py) drives exactly like its multi-file source folder.

    python roar_racing/check_single_file.py RACE_LOG.npz [--src ROAR_Competition/competition_code_apex_rl]
                                                        [--single ROAR_Competition/competition_code]

No simulator: both RoarCompetitionSolution classes get the same sensor readings, tick by tick, taken from a
recorded race (evaluate.py --log), once as recorded and once with random noise added (to reach more branches:
fence guard, envelope, RL mask edges). Every control dict must be identical (exact float equality).
"""
import argparse
import asyncio
import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Sensor:
    def __init__(self):
        self.value = None

    def get_last_gym_observation(self):
        return self.value

    def get_last_observation(self):
        return self.value


class Vehicle:
    async def apply_action(self, control):
        self.last = dict(control)


def load(folder, name):
    sys.path.insert(0, folder)
    try:
        spec = importlib.util.spec_from_file_location(name, os.path.join(folder, "submission.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(folder)
    return mod.RoarCompetitionSolution


def observations(log, noise, seed):
    z = np.load(log, allow_pickle=True)
    cols = list(z["cols"])
    d = z["data"]
    x, y, zz, yaw, speed = (d[:, cols.index(c)] for c in ("x", "y", "z", "yaw", "speed"))
    hd = np.arctan2(np.gradient(y), np.gradient(x))          # velocity direction from the recorded path
    rng = np.random.default_rng(seed)
    for t in range(len(d)):
        dx, dy, dyaw, dv, dh = (rng.normal(0, s) for s in (0.5, 0.5, 0.05, 1.0, 0.1)) if noise else (0,) * 5
        v = max(speed[t] + dv, 0.0)
        yield (np.array([x[t] + dx, y[t] + dy, zz[t]]), np.array([0.0, 0.0, yaw[t] + dyaw]),
               np.array([v * np.cos(hd[t] + dh), v * np.sin(hd[t] + dh), 0.0]))


async def replay(classes, obs):
    sols, sensors = [], []
    for cls in classes:
        s = dict(loc=Sensor(), vel=Sensor(), rpy=Sensor())
        sol = cls([], Vehicle(), None, s["loc"], s["vel"], s["rpy"], None, None)
        sols.append(sol)
        sensors.append(s)
    n, first = 0, True
    for loc, rpy, vel in obs:
        for s in sensors:
            s["loc"].value, s["rpy"].value, s["vel"].value = loc.copy(), rpy.copy(), vel.copy()
        if first:
            for sol in sols:
                await sol.initialize()
            first = False
        outs = [await sol.step() for sol in sols]
        if outs[0] != outs[1]:
            raise SystemExit(f"MISMATCH at tick {n}: {outs[0]} vs {outs[1]}")
        n += 1
    return n, sols[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--src", default=os.path.join(ROOT, "ROAR_Competition", "competition_code_apex_rl"))
    ap.add_argument("--single", default=os.path.join(ROOT, "ROAR_Competition", "competition_code"))
    a = ap.parse_args()
    classes = [load(os.path.abspath(a.src), "sub_multi"), load(os.path.abspath(a.single), "sub_single")]
    for noise in (False, True):
        n, sol = asyncio.run(replay(classes, observations(a.log, noise, seed=1)))
        c = sol.controller
        print(f"{'noisy' if noise else 'recorded':8s} inputs: {n} ticks, all controls identical "
              f"(RL policy loaded: {c.rl_policy is not None}, RL mask stations: {int(np.sum(c.rl_mask > 0))})")


if __name__ == "__main__":
    main()
