"""Race a list of configs on a pool of sims; print race time, respawns and per-section times per config.

    python roar_racing/batch_eval.py batch.json --ports 2000 2010 2020 2030 [--rep 2] [--noise 2]

batch.json: list of override dicts (as for evaluate.py --params: "_line", controller fields, "_noise", ...),
each with a "_tag". --rep repeats every config; --noise adds that many noisy copies (seeds 300+k,
steer 0.01, throttle 0.03). Results are appended to <batch>.results.jsonl.
"""
import argparse
import json
import os
import sys
import threading
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from corner_bo import Track, run_race, GROUPS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--ports", type=int, nargs="+", default=[2000, 2010, 2020, 2030])
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--noise", type=int, default=0)
    ap.add_argument("--micro", type=int, default=0, help="copies with tiny action noise (0.002): chaos, not driving")
    ap.add_argument("--seed0", type=int, default=0, help="offset added to the noise seeds")
    ap.add_argument("--src", default=None)
    ap.add_argument("--vp", default=None)
    a = ap.parse_args()
    cfgs = json.load(open(a.batch))
    jobs = []
    for c in cfgs:
        for r in range(a.rep):
            jobs.append(dict(c))
        for k in range(a.noise):
            j = dict(c)
            j["_noise"] = {"seed": 300 + a.seed0 + k, "steer": 0.01, "throttle": 0.03}
            j["_tag"] = c.get("_tag", "?") + "~n"
            jobs.append(j)
        for k in range(a.micro):
            j = dict(c)
            j["_noise"] = {"seed": 500 + a.seed0 + k, "steer": 0.002, "throttle": 0.002}
            j["_tag"] = c.get("_tag", "?") + "~m"
            jobs.append(j)
    tr = Track(a.src, json.load(open(a.vp)) if a.vp else None)
    out_dir = os.path.splitext(os.path.abspath(a.batch))[0] + "_logs"
    os.makedirs(out_dir, exist_ok=True)
    lock = threading.Lock()
    res_f = open(os.path.splitext(a.batch)[0] + ".results.jsonl", "a")
    q = list(enumerate(jobs))
    agg = defaultdict(list)

    def worker(port):
        while True:
            with lock:
                if not q:
                    return
                n, job = q.pop(0)
            tag = job.get("_tag", str(n))
            ov = {k: v for k, v in job.items() if k not in ("_tag", "_retried")}
            log = os.path.join(out_dir, f"{n:03d}_{tag.replace('/', '_')}.npz")
            res = run_race(ov.pop("_line", None) or "", port, log, ov) if "_line" in job else \
                run_race_noline(port, log, ov)
            if "error" in res and not job.get("_retried"):      # sim/connection failure, not a crash: retry once
                with lock:
                    print(f"[{n}] {tag} error on port {port}, retrying: {res['error'][-120:]!r}", flush=True)
                    q.append((n, dict(job, _retried=1)))
                continue
            sec, cg = tr.section_times(log, crashed=bool(res.get("respawns"))) if os.path.exists(log) else ({}, None)
            with lock:
                agg[tag].append((res, sec))
                res_f.write(json.dumps(dict(n=n, tag=tag, job=job, res=res, sec=sec, crash_g=cg)) + "\n")
                res_f.flush()
                print(f"[{n}] {tag:24s} t={res.get('elapsed')} resp={res.get('respawns')} clr={res.get('min_clear')} "
                      f"crash_g={cg} " + " ".join(f"{g}:{v:.2f}" for g, v in sorted(sec.items())), flush=True)

    ts = [threading.Thread(target=worker, args=(p,)) for p in a.ports]
    [t.start() for t in ts]
    [t.join() for t in ts]
    print("\nsummary (mean over clean runs; crashes counted separately)")
    for tag, rs in agg.items():
        rs = [(r, s) for r, s in rs if "error" not in r]
        ok = [r for r, s in rs if not r.get("respawns") and r.get("elapsed")]
        secs = [s for r, s in rs if not r.get("respawns") and r.get("elapsed")]
        t = np.mean([r["elapsed"] for r in ok]) if ok else float("nan")
        sm = {g: np.mean([s[g] for s in secs if g in s]) for g in range(len(GROUPS)) if any(g in s for s in secs)}
        print(f"{tag:24s} n={len(rs)} crashes={len(rs) - len(ok)} t={t:.2f} "
              + " ".join(f"{g}:{v:.3f}" for g, v in sm.items()))


def run_race_noline(port, log, ov):
    """Like corner_bo.run_race but with the submission's own line."""
    import subprocess
    pf = log.replace(".npz", ".json")
    json.dump(ov, open(pf, "w"))
    p = subprocess.run([sys.executable, os.path.join(HERE, "evaluate.py"), "--port", str(port), "--params", pf,
                        "--log", log, "--max-seconds", "600", "--abort-on-respawn"],
                       capture_output=True, text=True, timeout=900)
    for ln in p.stdout.splitlines():
        if ln.startswith("RESULT"):
            return json.loads(ln[len("RESULT "):])
    return {"error": (p.stderr or p.stdout)[-400:]}


if __name__ == "__main__":
    main()
