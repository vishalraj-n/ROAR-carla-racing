"""Build and compare the two Monza local residual experiments.

    python roar_racing/local_residual.py runs/sweeps/local_residual_v1 --prepare
    python roar_racing/local_residual.py runs/sweeps/local_residual_v1

Run evaluate.py with each generated JSON via --params and save the log next
to it (e.g. line_075.json -> line_075.npz). Never overwrites the submission.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from compare_runs import C, LN, LAPLEN, SEG, S, TREE
from retime import retime
from splice_line import splice

ROOT = Path(__file__).resolve().parents[1]
LINES = ROOT / "runs" / "lines"
COMP = ROOT / "ROAR_Competition" / "competition_code_fast"
SPLITS = [(900, 1020), (1020, 1200), (900, 1200), (3800, 4200), (3900, 4000)]


def prepare(out, seed=None):
    out.mkdir(parents=True, exist_ok=True)
    vp = json.loads((COMP / "provenance.json").read_text())["cfg"]["retime"]["vp"]
    vp["regions_src"] = str(LINES / "cm135_190_30.npz")
    retime(COMP / "racing_line.npz", out / "control_profile.npz", vp)
    with np.load(out / "control_profile.npz") as control:
        if not np.array_equal(control["v"], LN["v"]):
            raise ValueError("Retiming did not reproduce the submission's baseline speed profile")

    configs = {"baseline": {}, "brake_ramp": {"_brake_residual": [[903, 11, -2.0]]},
               "brake_release": {"_brake_residual": [[973, 14, 2.0]]}}
    base = dict(LN)
    a, b = np.searchsorted(S, [3850, 4060])
    with np.load(ROOT / "runs" / "margins_135_190.npz") as margins:
        for name, donor in [("line_075", "cms_0.75"), ("line_b035", "cmsb_0.35")]:
            with np.load(LINES / f"{donor}.npz") as source:
                if not np.array_equal(source["center"], base["center"]):
                    raise ValueError(f"Mismatched station grid: {donor}")
                line = splice(base, source, a, b, blend=25)
            changed = line["alpha"] != base["alpha"]
            for side, sign in [("left", 1), ("right", -1)]:
                clearance = sign * (base[f"fence_{side}"] - line["alpha"])
                if np.any(clearance[changed] < margins[f"margin_{side}"][changed] - 1e-6):
                    raise ValueError(f"{name} violates the {side} wall margin")
            geometry, profile = (out / f"{name}_{suffix}.npz" for suffix in ("geometry", "profile"))
            np.savez(geometry, **line)
            retime(geometry, profile, vp)
            configs[name] = {"_line": str(profile.resolve())}
    for name, config in configs.items():
        if seed is not None:
            config["_noise"] = {"seed": seed, "steer": 0.01, "throttle": 0.03}
        (out / f"{name}.json").write_text(json.dumps(config) + "\n")


def project(pos):
    """Project each sample onto the nearer adjacent centerline segment."""
    idx = TREE.query(pos)[1]
    start = np.column_stack(((idx - 1) % len(C), idx))
    rel = pos[:, None, :] - C[start]
    edge = C[(start + 1) % len(C)] - C[start]
    u = np.clip(np.sum(rel * edge, axis=2) / SEG[start] ** 2, 0, 1)
    cand = (S[start] + u * SEG[start]) % LAPLEN
    nearest = np.argmin(np.sum((rel - u[:, :, None] * edge) ** 2, axis=2), axis=1)
    s = cand[np.arange(len(pos)), nearest]
    return np.unwrap(s, period=LAPLEN)


def read_run(path):
    with np.load(path) as f:
        result = json.loads(f["result"].item())
        if result["elapsed"] is None or result["respawns"]:
            return result, None
        pos = f["data"][:, :2]
        s, ticks = np.unique(np.maximum.accumulate(project(pos)), return_index=True)
        speed = f["data"][:, list(f["cols"]).index("speed")][ticks]
    endpoints = np.array(SPLITS) + LAPLEN * np.arange(3)[:, None, None]
    if endpoints.min() < s[0] or endpoints.max() > s[-1]:
        raise ValueError(f"{path}: missing one or more split crossings")
    splits = np.diff(np.interp(endpoints, s, 0.05 * ticks), axis=2)[..., 0]
    stations = np.array([1200, 3800, 3900, 4000, 4200]) + LAPLEN * np.arange(3)[:, None]
    return result, (splits, np.interp(stations, s, speed))


def report(out):
    base, base_data = read_run(out / "baseline.npz")
    if base_data is None:
        raise ValueError("Baseline did not finish cleanly")
    print("Deltas vs baseline (negative = faster); split times are means of the three laps.")
    print("name              race    Δrace  hits  clear   Δ900–1020   Δ1020–1200   Δ900–1200   Δ3800–4200   Δ3900–4000")
    for cfg in sorted(out.glob("*.json")):
        path = cfg.with_suffix(".npz")
        if not path.exists():
            continue
        r, data = read_run(path)
        if data is None:
            print(f"{cfg.stem:16} did not finish cleanly: {r}")
            continue
        ds = (data[0] - base_data[0]).mean(axis=0)
        print(f"{cfg.stem:16} {r['elapsed']:7.2f} {r['elapsed']-base['elapsed']:+8.2f}"
              f" {r['collision_steps']:5} {r['min_clear']:6.3f}" + "".join(f" {v:+12.3f}" for v in ds))
        if cfg.stem != "baseline":
            print("  Δspeed at 1200/3800/3900/4000/4200 m (km/h): "
                  + ", ".join(f"{v:+.2f}" for v in 3.6 * (data[1] - base_data[1]).mean(axis=0)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--seed", type=int, help="add matched steering/throttle noise to the generated configs")
    args = ap.parse_args()
    if args.prepare:
        prepare(args.out, seed=args.seed)
    else:
        report(args.out)
