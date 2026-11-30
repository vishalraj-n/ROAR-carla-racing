"""Race submission folders (through their own submission.py) in parallel on several sims.

    python roar_racing/folder_batch.py --dirs ROAR_Competition/competition_code_apex_rl ... --micro 20 \
        --out runs/rl/reliab/r1 [--clean 2] [--ports 2000 2010 2020 2030] [--seed0 6000] [--noise 0.01 0.03]

Every folder gets the same noise seeds (paired), jobs are interleaved across folders so a batch stopped early
stays balanced. Writes <out>.results.jsonl (one line per race) and logs to <out>_logs/, then prints races,
crashes (with the lap and station) and mean time per folder. numpy is pinned to one thread per race (the tiny
policy network gains nothing from BLAS threads, and 4 parallel races would fight over the CPU).
"""
import argparse
import collections
import json
import os
import subprocess
import sys
import threading

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--micro", type=int, default=10)
    ap.add_argument("--clean", type=int, default=0)
    ap.add_argument("--ports", type=int, nargs="+", default=[2000, 2010, 2020, 2030])
    ap.add_argument("--seed0", type=int, default=6000)
    ap.add_argument("--noise", type=float, nargs=2, default=[0.002, 0.002],
                    help="steer / throttle noise std of the noisy races (stress test: 0.01 0.03)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    logs = a.out + "_logs"
    os.makedirs(logs, exist_ok=True)
    jobs = []
    for k in range(max(a.micro, a.clean)):
        for d in a.dirs:
            if k < a.clean:
                jobs.append((d, None))
            if k < a.micro:
                jobs.append((d, a.seed0 + k))
    q = list(enumerate(jobs))
    lock = threading.Lock()
    res_f = open(a.out + ".results.jsonl", "a")
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def worker(port):
        while True:
            with lock:
                if not q:
                    return
                n, (d, seed) = q.pop(0)
            name = os.path.basename(os.path.normpath(d))
            log = os.path.join(logs, f"{n:03d}_{name}_{'clean' if seed is None else seed}.npz")
            cmd = [sys.executable, os.path.join(HERE, "evaluate.py"), "--comp-dir", d, "--port", str(port),
                   "--max-seconds", "600", "--log", log]
            if seed is not None:
                pf = log.replace(".npz", ".params.json")
                json.dump({"_noise": {"seed": seed, "steer": a.noise[0], "throttle": a.noise[1]}}, open(pf, "w"))
                cmd += ["--params", pf]
            out = subprocess.run(cmd, capture_output=True, text=True, env=env).stdout
            line = [l for l in out.splitlines() if l.startswith("RESULT")]
            res = json.loads(line[-1][7:]) if line else {"error": out[-300:]}
            row = dict(n=n, dir=name, seed=seed, res=res)
            with lock:
                res_f.write(json.dumps(row) + "\n")
                res_f.flush()
                print(f"[{n}] {name:28s} seed {seed} t={res.get('elapsed')} resp={res.get('respawns')} "
                      f"wall={res.get('wall')}", flush=True)

    ts = [threading.Thread(target=worker, args=(p,)) for p in a.ports]
    [t.start() for t in ts]
    [t.join() for t in ts]
    summarize(a.out)


def summarize(out):
    rows = [json.loads(l) for l in open(out + ".results.jsonl")]
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["dir"], "clean" if r["seed"] is None else "micro")].append(r)
    for (d, kind), rs in sorted(by.items()):
        bad = [r for r in rs if r["res"].get("respawns") or not r["res"].get("elapsed")]
        ok = [r["res"]["elapsed"] for r in rs if r not in bad]
        where = []
        for r in bad:
            f = [f for f in os.listdir(out + "_logs") if f.startswith(f"{r['n']:03d}_") and f.endswith(".npz")]
            if f:
                z = np.load(os.path.join(out + "_logs", f[0]), allow_pickle=True)
                X, c = z["data"], list(z["cols"])
                col = np.where(X[:, c.index("collision")] > 100)[0]
                k = col[0] if len(col) else len(X) - 1
                where.append((int(X[k, c.index("idx")]), int(z["progress"][k] // 2774) + 1 if len(z["progress"]) > k else None))
        print(f"{d:28s} {kind:5s} races {len(rs):3d} crashes {len(bad)} {where} "
              f"mean {np.mean(ok) if ok else float('nan'):.3f} min {min(ok) if ok else float('nan'):.2f} "
              f"max {max(ok) if ok else float('nan'):.2f}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--summary"]:
        summarize(sys.argv[2])
    else:
        main()
