"""Diagnose baseline telemetry and validate an Optuna acceleration residual on held-out seeds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from accel_residual import BOUNDS, station_grid
from vehicle_model import accel_full_throttle, max_decel

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COMP = ROOT / "ROAR_Competition" / "competition_code_fast"
SWEEPS = ROOT / "runs" / "sweeps"


def diagnose(path):
    with np.load(path) as log:
        d = dict(zip(log["cols"], log["data"].T))
        r = json.loads(log["result"].item())
        if r["elapsed"] is None or r["respawns"]:
            raise ValueError("Use a clean baseline log for diagnosis")
    with np.load(COMP / "racing_line.npz") as line:
        idx = d["idx"].astype(int)
        s = station_grid(line["center"])[0][idx]
    p = json.loads((COMP / "controller_params.json").read_text())
    speed = d["speed"]
    dt = 0.05
    measured = np.r_[np.nan, np.diff(speed) / dt]
    if "a_meas" in d:
        measured = np.where(np.isfinite(d["a_meas"]), d["a_meas"], measured)
    lag = round(p["lag_s"] / dt)

    def previous(values):
        return np.pad(values, (lag, 0), mode="edge")[:len(values)]

    error = d["v_tgt"] - speed
    miss = (np.arange(len(speed)) >= round(15 / dt)) & (error > 0.5)
    envelope = d["a_req"] > 0
    power = d["throttle"] >= 0.98
    interior = (~envelope & ~power & (d["brake"] < 0.98) &
                (d["a_des"] < accel_full_throttle(speed) - 0.2) &
                (d["a_des"] > -max_decel(speed) + 0.2))
    if "a_pre_limits" in d:
        interior &= ~np.isfinite(d["a_pre_limits"]) | (d["a_des"] == d["a_pre_limits"])
    gap = previous(d["a_des"]) - measured
    track = miss & interior & previous(interior) & (gap > 0.5)
    print(f"{miss.sum()} below-target ticks; {np.sum(miss & power)} near full throttle, "
          f"{np.sum(miss & envelope)} envelope active, {track.sum()} apparent tracking-gap ticks.")
    print("Centerline m    Ticks    Mean speed error (m/s)    Mean lagged accel gap (m/s²)")
    for start in np.unique((s[track] // 25).astype(int) * 25):
        mask = track & (s >= start) & (s < start + 25)
        if mask.sum() >= 8:
            print(f"{start:4d}–{start + 25:<4d}    {mask.sum():5d}    {error[mask].mean():21.2f}"
                  f"    {gap[mask].mean():26.2f}")


def select_candidate(study):
    with (SWEEPS / f"{study}.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    eligible = [r for r in rows if r.get("elapsed") is not None and r.get("respawns") == 0
                and r.get("min_clear") is not None and any(r["cfg"]["_accel_residual"].values())]
    if not eligible:
        raise ValueError("No nonzero residual completed a clean tuning race")
    return min(eligible, key=lambda r: (r["score"], r["i"]))


def evaluate(out, name, port, config):
    path = out / f"{name}.npz"
    params = path.with_suffix(".json")
    params.write_text(json.dumps(config) + "\n")
    with path.with_suffix(".txt").open("w") as stream:
        subprocess.run([sys.executable, str(HERE / "evaluate.py"), "--port", str(port),
                        "--params", str(params), "--log", str(path), "--max-seconds", "345",
                        "--abort-on-respawn"], stdout=stream, stderr=subprocess.STDOUT,
                       check=True, timeout=420)
    return read_run(path, config)


def read_run(path, config):
    with np.load(path) as f:
        if json.loads(f["overrides"].item()) != config:
            raise ValueError(f"Unexpected config in {path}")
        return json.loads(f["result"].item())


def clean(r):
    return r["elapsed"] is not None and r["respawns"] == 0 and r["min_clear"] is not None


def verify(study, out, pairs, reuse_baselines=False, reuse_repeats=False):
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    winner = select_candidate(study)
    zero = dict.fromkeys(BOUNDS, 0.0)

    def pair(seed, port):
        noise = {"_noise": {"seed": seed, "steer": 0.01, "throttle": 0.03}}
        baseline = f"baseline_{seed}"
        off = dict(noise, _accel_residual=zero)
        if reuse_baselines:
            first = read_run(out / f"{baseline}.npz", noise)
        else:
            first = evaluate(out, baseline, port, off)
        name = f"repeat_{seed}"
        if reuse_repeats:
            repeat = read_run(out / f"{name}.npz", off)
        on = dict(noise, **winner["cfg"])
        candidate = evaluate(out, f"candidate_{seed}", port, on)
        if not reuse_repeats:
            repeat = evaluate(out, name, port, off)
        return dict(seed=seed, port=port, first=first, candidate=candidate, repeat=repeat)

    with ThreadPoolExecutor(max_workers=len(pairs)) as pool:
        rows = list(pool.map(lambda p: pair(*p), pairs))
    # Use the largest observed within-seed baseline spread (minimum one sim tick).
    # Each candidate must beat the faster baseline by more than that spread and
    # match or exceed both baselines' clearance, not just improve the mean.
    all_baselines_clean = all(clean(r[k]) for r in rows for k in ("first", "repeat"))
    spread = (max(abs(r["first"]["elapsed"] - r["repeat"]["elapsed"]) for r in rows)
              if all_baselines_clean else None)
    noise_floor = round(max(0.05, spread), 3) if spread is not None else None
    for r in rows:
        a, b, c = r["first"], r["repeat"], r["candidate"]
        complete = all(clean(run) for run in (a, b, c))
        r["gain"] = round(min(a["elapsed"], b["elapsed"]) - c["elapsed"], 3) if complete else None
        r["clearance_delta"] = round(c["min_clear"] - max(a["min_clear"], b["min_clear"]), 3) if complete else None
        r["pass"] = (complete and noise_floor is not None and r["gain"] > noise_floor
                     and r["clearance_delta"] >= 0)
    report = dict(study=study, trial=winner, baseline_spread=round(spread, 3) if spread is not None else None,
                  noise_floor=noise_floor,
                  accepted=all(r["pass"] for r in rows), pairs=rows, wall=round(time.monotonic()-start, 1))
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    diag = sub.add_parser("diagnose")
    diag.add_argument("log", type=Path)
    val = sub.add_parser("verify")
    val.add_argument("--study", required=True)
    val.add_argument("--out", type=Path, required=True)
    val.add_argument("--pairs", nargs="+", required=True, metavar="SEED:PORT")
    val.add_argument("--reuse-baselines", action="store_true",
                     help="reuse baseline_<seed>.npz from the stock, residual-off controller on the same port")
    val.add_argument("--reuse-repeats", action="store_true",
                     help="reuse repeat_<seed>.npz from the all-zero residual on the same port")
    args = ap.parse_args()
    if args.command == "diagnose":
        diagnose(args.log)
    else:
        pairs = [tuple(map(int, p.split(":"))) for p in args.pairs]
        if (len(pairs) < 2 or any(len(p) != 2 for p in pairs)
                or any(len(set(v)) != len(pairs) for v in zip(*pairs))):
            val.error("give at least two distinct SEED:PORT pairs, one per server")
        verify(args.study, args.out, pairs, args.reuse_baselines, args.reuse_repeats)


if __name__ == "__main__":
    main()
