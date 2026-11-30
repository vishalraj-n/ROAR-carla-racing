"""Paired race comparison of an RL actor against the normal controller on one sim.

    python roar_racing/rl_compare.py runs/rl/sac4/actor_300000.npz --n 8 --port 2030 [--out file.jsonl] [--rl-only]

For each i < n: a clean race and a micro-noise race (seed i) with the actor, then the same two with the
normal controller, so each noisy pair sees identical noise. The actor races with its run's controller
overrides and mask (read from <run>/args.json). Prints mean/std/crashes per arm and the paired deltas.
Do not run while rl_watch.py uses the same port.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from corner_bo import run_race  # noqa: E402

LINE = os.path.join(ROOT, "runs", "lines", "safe_a4.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("actor")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--port", type=int, default=2030)
    ap.add_argument("--line", default=None, help="default: the run's --line (args.json), else the safe line")
    ap.add_argument("--noise", type=float, nargs=2, default=[0.002, 0.002], help="micro noise steer/throttle std")
    ap.add_argument("--out", default=None)
    ap.add_argument("--mask", default=None, help="json [[lo, hi], ...]: override the run's mask (e.g. transfer test)")
    ap.add_argument("--rl-only", action="store_true", help="skip the normal arm (checkpoint screening)")
    a = ap.parse_args()
    actor = os.path.abspath(a.actor)
    run = os.path.dirname(actor)
    args = json.load(open(os.path.join(run, "args.json")))
    a.line = os.path.abspath(a.line or args.get("line") or LINE)
    print("line", a.line, flush=True)
    pol = {"_rl_policy": actor}
    pol.update(json.loads(args.get("overrides") or "{}"))
    if a.mask or args.get("mask"):
        pol["_rl_mask"] = json.loads(a.mask or args["mask"])
    print("mask", pol.get("_rl_mask"), flush=True)
    out = a.out or actor.replace(".npz", "_compare.jsonl")
    logs = out.replace(".jsonl", "_logs")
    os.makedirs(logs, exist_ok=True)
    rows = []
    for i in range(a.n):
        for noisy in (False, True):
            for arm, extra in (("rl", pol),) + ((("normal", {}),) if not a.rl_only else ()):
                e = dict(extra)
                if noisy:
                    e["_noise"] = {"seed": 1000 + i, "steer": a.noise[0], "throttle": a.noise[1]}
                log = os.path.join(logs, f"{arm}_{i}_{int(noisy)}.npz")
                res = run_race(a.line, a.port, log, e)
                r = dict(arm=arm, i=i, noisy=noisy, t=res.get("elapsed"), respawns=res.get("respawns"),
                         min_clear=res.get("min_clear"), err=res.get("error"), when=time.time())
                rows.append(r)
                with open(out, "a") as f:
                    f.write(json.dumps(r) + "\n")
                print(time.strftime("%H:%M:%S"), r, flush=True)
    # closest approach of the car centre to a fence where the line itself runs within 1.7 m of one
    # (the hairpin approach 2702-2740 is 1.35 m): a residual that drifts toward a fence there brushes it
    ln = np.load(a.line)
    room_l, room_r = ln["fence_left"] - ln["alpha"], ln["alpha"] - ln["fence_right"]
    near = np.minimum(room_l, room_r) < 1.7
    if pol.get("_rl_mask"):                    # only where the policy acts (elsewhere both arms drive alike)
        from controller import station_mask
        near &= station_mask(len(room_l), pol["_rl_mask"]) > 0
    tight = np.where(near)[0]

    def fence_room(log):
        if not os.path.exists(log):
            return None
        d = np.load(log, allow_pickle=True)
        X, c = d["data"], list(d["cols"])
        idx = X[:, c.index("idx")].astype(int) % len(room_l)
        cte = X[:, c.index("cte")]
        side = np.where(room_l[idx] < room_r[idx], room_l[idx] - cte, room_r[idx] + cte)
        m = np.isin(idx, tight)
        return float(side[m].min()) if m.any() else None

    for arm in ("rl", "normal"):
        fr = [fence_room(os.path.join(logs, f"{r['arm']}_{r['i']}_{int(r['noisy'])}.npz")) for r in rows if r["arm"] == arm]
        fr = [x for x in fr if x is not None]
        if fr:
            print(f"{arm:6s} centre-to-fence in tight zones: mean {np.mean(fr):.2f} m, worst {np.min(fr):.2f} m")
    for noisy in (False, True):
        tag = "micro" if noisy else "clean"
        for arm in ("rl", "normal"):
            rr = [r for r in rows if r["arm"] == arm and r["noisy"] == noisy]
            t = np.array([r["t"] for r in rr if r["t"] is not None])
            crashes = sum(1 for r in rr if r["t"] is None or r["respawns"])
            print(f"{tag:5s} {arm:6s} n {len(rr)} crashes {crashes} mean {t.mean() if len(t) else float('nan'):.3f} "
                  f"std {t.std() if len(t) else float('nan'):.3f} min {t.min() if len(t) else float('nan'):.2f}")
        d = [r1["t"] - r2["t"] for r1 in rows for r2 in rows
             if r1["arm"] == "rl" and r2["arm"] == "normal" and r1["i"] == r2["i"] and r1["noisy"] == noisy == r2["noisy"]
             and r1["t"] is not None and r2["t"] is not None]
        if d:
            print(f"{tag:5s} paired delta rl-normal: mean {np.mean(d):+.3f} s  (n {len(d)}, "
                  f"{sum(x < 0 for x in d)} faster / {sum(x > 0 for x in d)} slower)")


if __name__ == "__main__":
    main()
