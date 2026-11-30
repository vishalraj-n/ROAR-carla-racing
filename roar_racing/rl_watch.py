"""Race every new actor checkpoint of an RL run in full official-style races on one sim.

    python roar_racing/rl_watch.py runs/rl/sac1 --port 2030 [--races 2]

Writes <run>/eval.jsonl: one line per race (checkpoint step, race time, respawns, section times).
Race k uses tiny action noise when k is odd (seed = step + k), clean otherwise. Newest checkpoint first;
skipped ones are raced later if there is time. Also races the normal controller once as a reference.
"""
import argparse
import glob
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from corner_bo import Track, run_race  # noqa: E402

LINE = os.path.join(ROOT, "runs", "lines", "safe_a4.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--port", type=int, default=2030)
    ap.add_argument("--races", type=int, default=2)
    ap.add_argument("--line", default=None, help="default: the run's --line (args.json), else the safe line")
    a = ap.parse_args()
    run = os.path.abspath(a.run)
    _args_f = os.path.join(run, "args.json")
    _run_line = json.load(open(_args_f)).get("line") if os.path.exists(_args_f) else None
    a.line = os.path.abspath(a.line or _run_line or LINE)
    tr = Track(a.line, json.load(open(a.line.replace(".npz", ".vp.json"))))
    out = os.path.join(run, "eval.jsonl")
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["step"] for l in open(out)}
    logs = os.path.join(run, "eval_logs")
    os.makedirs(logs, exist_ok=True)

    def race(step, extra, k):
        log = os.path.join(logs, f"{step}_{k}.npz")
        res = run_race(a.line, a.port, log, extra)
        sec, _ = tr.section_times(log, crashed=bool(res.get("respawns"))) if os.path.exists(log) else ({}, None)
        row = dict(step=step, k=k, t=res.get("elapsed"), respawns=res.get("respawns"), noise=bool(k % 2),
                   sec={str(g): round(v, 3) for g, v in sec.items()}, err=res.get("error"), when=time.time())
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(time.strftime("%H:%M:%S"), row, flush=True)

    args_f = os.path.join(run, "args.json")
    run_args = json.load(open(args_f)) if os.path.exists(args_f) else {}
    ctrl_over = json.loads(run_args.get("overrides") or "{}")
    if run_args.get("mask"):
        ctrl_over["_rl_mask"] = json.loads(run_args["mask"])     # race with the mask the run trained with
    if -1 not in done:
        race(-1, {}, 0)
        done.add(-1)
    while True:
        ck = {}
        for f in glob.glob(os.path.join(run, "actor_*.npz")):
            m = re.search(r"actor_(\d+)\.npz$", f)
            if m:
                ck[int(m.group(1))] = f
        todo = sorted((s for s in ck if s not in done), reverse=True)
        if not todo:
            if os.path.exists(os.path.join(run, "final.zip")) and not os.path.exists(os.path.join(run, "actor_final.npz")):
                break
            time.sleep(30)
            continue
        s = todo[0]
        for k in range(a.races):
            extra = {"_rl_policy": ck[s]}
            extra.update(ctrl_over)               # the run's controller settings (rl_off_m, rl_v, rl_cap, ...)
            if k % 2:
                extra["_noise"] = {"seed": s % 100000 + k, "steer": 0.002, "throttle": 0.002}
            race(s, extra, k)
        done.add(s)


if __name__ == "__main__":
    main()
