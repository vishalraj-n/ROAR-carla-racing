"""Run many evaluate.py configs in parallel across a pool of sim servers.

    python roar_racing/sweep.py sweep.json [--ports 2000 2010 ...] [--name tag]

sweep.json: list of dicts. Each dict may contain:
  "line": {...VehicleParams fields..., "margin": m}  -> racing line built (cached) for this config
  any ControllerParams field                         -> controller override
Results appended to runs/sweeps/<name>.jsonl and printed sorted by time.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import queue

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable


def line_file(spec):
    key = hashlib.md5(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:10]
    out = os.path.join(ROOT, "runs", "lines", f"line_{key}.npz")
    if not os.path.exists(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        spec = dict(spec)
        margin = spec.pop("margin", 1.8)
        vj = out.replace(".npz", ".json")
        json.dump(spec, open(vj, "w"))
        subprocess.run([PY, os.path.join(HERE, "racing_line.py"), "--vehicle", vj, "--margin", str(margin),
                        "--out", out], check=True, stdout=subprocess.DEVNULL)
    return out


def retime_file(spec):
    """spec = {"src": line.npz, "vp": {VehicleParams fields..., "corner_scales": [...]}}"""
    key = hashlib.md5(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:10]
    out = os.path.join(ROOT, "runs", "lines", f"rt_{key}.npz")
    if not os.path.exists(out):
        sys.path.insert(0, HERE)
        from retime import retime
        tmp = f"{out}.{os.getpid()}.{threading.get_ident()}.tmp.npz"
        retime(spec["src"], tmp, spec["vp"])
        os.replace(tmp, out)
    return out


def run_one(cfg, port, name, i, abort_on_respawn=False):
    ov = {k: v for k, v in cfg.items() if k not in ("line", "retime")}
    if "line" in cfg:
        ov["_line"] = line_file(cfg["line"])
    if "retime" in cfg:
        ov["_line"] = retime_file(cfg["retime"])
    pf = os.path.join(ROOT, "runs", "sweeps", f"{name}_{i}.json")
    json.dump(ov, open(pf, "w"))
    log = os.path.join(ROOT, "runs", "sweeps", f"{name}_{i}.npz")
    p = subprocess.run([PY, os.path.join(HERE, "evaluate.py"), "--port", str(port), "--params", pf, "--log", log,
                        "--max-seconds", "600"] + (["--abort-on-respawn"] if abort_on_respawn else []),
                       capture_output=True, text=True, timeout=900)
    res = None
    for ln in p.stdout.splitlines():
        if ln.startswith("RESULT"):
            res = json.loads(ln[len("RESULT "):])
    if res is None:
        res = {"error": (p.stderr or p.stdout)[-500:]}
    return dict(i=i, cfg=cfg, **res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep")
    ap.add_argument("--ports", type=int, nargs="+", default=[2000, 2010, 2020, 2030, 2040, 2050])
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    cfgs = json.load(open(a.sweep))
    name = a.name or os.path.splitext(os.path.basename(a.sweep))[0]
    os.makedirs(os.path.join(ROOT, "runs", "sweeps"), exist_ok=True)
    # build lines up front (serially, avoids races on the cache)
    for c in cfgs:
        if "line" in c:
            line_file(c["line"])
        if "retime" in c:
            retime_file(c["retime"])
    q = queue.Queue()
    for i, c in enumerate(cfgs):
        q.put((i, c))
    results, lock = [], threading.Lock()
    out = open(os.path.join(ROOT, "runs", "sweeps", f"{name}.jsonl"), "a")

    def worker(port):
        while True:
            try:
                i, c = q.get_nowait()
            except queue.Empty:
                return
            r = run_one(c, port, name, i)
            with lock:
                results.append(r)
                out.write(json.dumps(r) + "\n"); out.flush()
                print(f"[{len(results)}/{len(cfgs)}] port {port}: {json.dumps(r)}", flush=True)

    ts = [threading.Thread(target=worker, args=(p,)) for p in a.ports]
    [t.start() for t in ts]
    [t.join() for t in ts]

    def key(r):
        if r.get("elapsed") is None:
            return 1e9
        return r["elapsed"] + 1000 * (r.get("respawns", 0) > 0)
    print("\n=== sorted ===")
    for r in sorted(results, key=key):
        print(f"{r.get('elapsed')}  respawns={r.get('respawns')} clear={r.get('min_clear')} cte={r.get('max_abs_cte')}  {json.dumps(r['cfg'])}")


if __name__ == "__main__":
    main()
