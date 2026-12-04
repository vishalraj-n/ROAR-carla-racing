"""Black-box tuning of the classical controller + racing line with Optuna, using a pool of sims.

    python roar_racing/tune.py --study ctrl_v1 --trials 120 [--ports 2000 2010 ...]
    python roar_racing/tune.py --space offsets --study local_caps --trials 25 --safe-clear 0.99

The offsets space starts at zero, holds the submission line/controller fixed,
and records each candidate's retiming config and evaluation log in runs/sweeps/.

Objective = race time (3 laps, official rules) + penalties:
  * any respawn (major collision)       -> 1000 + 10 * progress deficit
  * DNF                                 -> 2000
  * min fence clearance below SAFE_CLEAR -> 200 per metre below (robustness margin)
Results stored in runs/optuna.db (resumable) and runs/sweeps/<study>.jsonl.
"""
import argparse
import json
import os
import queue
import threading

import optuna

import sweep as sw
from accel_residual import BOUNDS, WINDOWS

SAFE_CLEAR = 1.30   # car centre to fence line (--safe-clear); the 319.65 s winner ran clean at 0.90


def suggest(trial):
    line = {
        "a_lat_max": trial.suggest_float("a_lat_max", 26.0, 46.0),
        "brake_scale": trial.suggest_float("brake_scale", 0.75, 1.05),
        "acc_scale": trial.suggest_float("acc_scale", 0.9, 1.1),
        "margin": trial.suggest_float("margin", 1.4, 2.2),
    }
    line = {k: round(v, 3) for k, v in line.items()}
    cfg = {
        "line": line,
        "lat_mode": "lqr",
        "lqr_q1": trial.suggest_float("lqr_q1", 0.1, 10.0, log=True),
        "lqr_q2": trial.suggest_float("lqr_q2", 0.001, 1.0, log=True),
        "lqr_q3": trial.suggest_float("lqr_q3", 0.3, 30.0, log=True),
        "lqr_q4": trial.suggest_float("lqr_q4", 0.001, 3.0, log=True),
        "lqr_r": trial.suggest_float("lqr_r", 3.0, 300.0, log=True),
        "lqr_preview_s": trial.suggest_float("lqr_preview_s", 0.0, 0.3),
        "kv": trial.suggest_float("kv", 0.5, 4.0),
        "ellipse_alat": line["a_lat_max"] * trial.suggest_float("ellipse_frac", 0.8, 1.6),
        "speed_preview_s": trial.suggest_float("speed_preview_s", 0.0, 0.3),
        "env_brake_frac": trial.suggest_float("env_brake_frac", 0.8, 1.05),
    }
    return cfg


LINES = []   # set from --lines
A_LAT_RANGE = [26.0, 40.0]
CS_RANGE = [0.8, 1.25]


def suggest_mt(trial):
    name = trial.suggest_categorical("src", LINES)
    src = os.path.join(sw.ROOT, "runs", "lines", name + ".npz")
    vp = {
        "a_lat_max": round(trial.suggest_float("a_lat_max", A_LAT_RANGE[0], A_LAT_RANGE[1]), 3),
        "brake_scale": round(trial.suggest_float("brake_scale", BS_RANGE[0], BS_RANGE[1]), 3),
        "corner_scales": [round(trial.suggest_float(f"cs{c}", CS_RANGE[0], CS_RANGE[1]), 3) for c in range(N_CS[0])],
    }
    if REGIONS_SRC[0]:   # corner regions fixed by another line (keeps cs<i> on the same corner)
        vp["regions_src"] = REGIONS_SRC[0]
    cfg = {
        "retime": {"src": src, "vp": vp},
        "lat_mode": "lqr",
        "lqr_q1": trial.suggest_float("lqr_q1", 0.2, 5.0, log=True),
        "lqr_q3": trial.suggest_float("lqr_q3", 1.0, 20.0, log=True),
        "lqr_r": trial.suggest_float("lqr_r", 10.0, 150.0, log=True),
        "lqr_preview_s": trial.suggest_float("lqr_preview_s", 0.0, 0.2),
        "kv": trial.suggest_float("kv", 0.8, 3.0),
        "ellipse_alat": vp["a_lat_max"] * trial.suggest_float("ellipse_frac", 1.0, 1.6),
        "env_brake_frac": trial.suggest_float("env_brake_frac", EBF_RANGE[0], EBF_RANGE[1]),
    }
    if DAMP[0]:   # LQR damping on lateral-velocity / yaw-rate errors (fishtail suppression)
        cfg["lqr_q2"] = trial.suggest_float("lqr_q2", 0.001, 3.0, log=True)
        cfg["lqr_q4"] = trial.suggest_float("lqr_q4", 0.001, 3.0, log=True)
        cfg["lag_s"] = trial.suggest_float("lag_s", 0.1, 0.3)
    return cfg


# Centerline metres, matching compare_runs.py. Avoid the saturated exit/fast complex.
OFFSET_WINDOWS = {
    "first_entry": (1000.0, 80.0),
    # Raw caps on the straight braking approach are inactive. The binding
    # turn-in cap propagates back through the braking pass to brake release.
    "hairpin_turn_in": (5513.0, 24.0),
    "hairpin_early_exit": (5522.0, 12.0),
}
OFFSET_LIMIT = 1.5  # m/s (~5.4 km/h) at each window center


def offset_baseline():
    """Reproduce the shipped line and controller; only the local caps may vary."""
    comp = os.path.join(sw.ROOT, "ROAR_Competition", "competition_code_fast")
    with open(os.path.join(comp, "controller_params.json")) as f:
        cfg = json.load(f)
    with open(os.path.join(comp, "provenance.json")) as f:
        vp = json.load(f)["cfg"]["retime"]["vp"]
    # Provenance paths are from the machine that exported the submission.
    if vp.get("regions_src"):
        vp["regions_src"] = os.path.join(sw.ROOT, "runs", "lines", os.path.basename(vp["regions_src"]))
    cfg["retime"] = {"src": os.path.join(comp, "racing_line.npz"), "vp": vp}
    return cfg


def suggest_offsets(trial, baseline):
    offsets = [[mid, radius, trial.suggest_float(name, -OFFSET_LIMIT, OFFSET_LIMIT)]
               for name, (mid, radius) in OFFSET_WINDOWS.items()]
    spec = baseline["retime"]
    return dict(baseline, retime=dict(spec, vp=dict(spec["vp"], speed_offsets=offsets)))


def suggest_accel_residual(trial):
    return {"_accel_residual": {name: trial.suggest_float(name, *bounds) for name, bounds in BOUNDS.items()}}


DAMP = [False]
REGIONS_SRC = [None]
N_CS = [9]                 # number of per-corner grip scales (lines with 10 corner regions need 10)
BS_RANGE = [0.85, 1.1]     # v1 vehicle model defaults; v2 model needs ~[0.75, 1.0]
EBF_RANGE = [0.85, 1.05]
SAFE = [SAFE_CLEAR]
LAP_IDX = 2775 * 3  # official waypoints x 3 laps


def score(res):
    if "error" in res or res.get("elapsed") is None:
        if res.get("respawns", 0) and res.get("respawns", 0) > 0:
            # crashed: rank by how far it got (more progress = better)
            return 1500.0 + 500.0 * (1.0 - res.get("progress", 0) / LAP_IDX)
        return 2500.0
    s = res["elapsed"]
    if res.get("respawns", 0) > 0:
        s += 1000.0
    mc = res.get("min_clear")
    if mc is not None and mc < SAFE[0]:
        s += 200.0 * (SAFE[0] - mc)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default="ctrl_v1")
    ap.add_argument("--trials", type=int, default=120)
    ap.add_argument("--ports", type=int, nargs="+", default=[2000, 2010, 2020, 2030, 2040, 2050])
    ap.add_argument("--seed-config", default=None, help="json of params to enqueue first")
    ap.add_argument("--space", default="lqr", choices=["lqr", "mt", "offsets", "accel-residual"],
                    help="offsets/accel-residual: tune local speed caps/acceleration with the submission line fixed")
    ap.add_argument("--lines", nargs="+", default=[])
    ap.add_argument("--alat-range", type=float, nargs=2, default=[26.0, 40.0])
    ap.add_argument("--cs-range", type=float, nargs=2, default=[0.8, 1.25])
    ap.add_argument("--damp", action="store_true", help="also tune lqr_q2/lqr_q4 (mt space)")
    ap.add_argument("--safe-clear", type=float, default=SAFE_CLEAR)
    ap.add_argument("--bs-range", type=float, nargs=2, default=[0.85, 1.1])
    ap.add_argument("--n-cs", type=int, default=9)
    ap.add_argument("--ebf-range", type=float, nargs=2, default=[0.85, 1.05])
    ap.add_argument("--regions-src", default=None, help="line npz whose curvature defines the corner regions")
    a = ap.parse_args()
    if a.regions_src:
        REGIONS_SRC[0] = os.path.abspath(a.regions_src)
    DAMP[0] = a.damp
    SAFE[0] = a.safe_clear
    BS_RANGE[:] = a.bs_range
    N_CS[0] = a.n_cs
    EBF_RANGE[:] = a.ebf_range
    LINES.extend(a.lines)
    A_LAT_RANGE[:] = a.alat_range
    CS_RANGE[:] = a.cs_range
    suggest_fn = suggest_mt if a.space == "mt" else suggest
    if a.space == "offsets":
        baseline = offset_baseline()
        suggest_fn = lambda trial: suggest_offsets(trial, baseline)
    elif a.space == "accel-residual":
        suggest_fn = suggest_accel_residual
    os.makedirs(os.path.join(sw.ROOT, "runs", "sweeps"), exist_ok=True)
    storage = f"sqlite:///{os.path.join(sw.ROOT, 'runs', 'optuna.db')}"
    study = optuna.create_study(study_name=a.study, storage=storage, direction="minimize",
                                load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(multivariate=True,
                                                                    n_startup_trials={"offsets": 10, "accel-residual": 7}.get(a.space, 18),
                                                                   seed=0))
    if a.space == "offsets":
        signature = {name: list(window) for name, window in OFFSET_WINDOWS.items()}
        if study.get_trials(deepcopy=False):
            if study.user_attrs.get("offset_windows") != signature:
                ap.error("existing study has a different search space; choose a new --study name")
        else:
            study.set_user_attr("offset_windows", signature)
            zero = dict.fromkeys(OFFSET_WINDOWS, 0.0)
            study.enqueue_trial(zero)
            for name in OFFSET_WINDOWS:
                for delta in (-1.0, 1.0):
                    study.enqueue_trial(dict(zero, **{name: delta}))
    if a.space == "accel-residual":
        signature = {"windows": [list(w) for w in WINDOWS], "bounds": {k: list(v) for k, v in BOUNDS.items()}}
        if study.get_trials(deepcopy=False):
            if study.user_attrs.get("accel_residual") != signature:
                ap.error("existing study has a different search space; choose a new --study name")
        else:
            study.set_user_attr("accel_residual", signature)
            study.enqueue_trial(dict.fromkeys(BOUNDS, 0.0))
    if a.seed_config:
        for p in json.load(open(a.seed_config)):
            study.enqueue_trial(p)
    out = open(os.path.join(sw.ROOT, "runs", "sweeps", f"{a.study}.jsonl"), "a")
    lock = threading.Lock()
    budget = {"left": a.trials}

    def worker(port):
        while True:
            with lock:
                if budget["left"] <= 0:
                    return
                budget["left"] -= 1
                trial = study.ask()
                cfg = suggest_fn(trial)
                if "line" in cfg:
                    sw.line_file(cfg["line"])  # build under lock (cache)
                if "retime" in cfg:
                    sw.retime_file(cfg["retime"])
            res = sw.run_one(cfg, port, a.study, trial.number, abort_on_respawn=True)
            val = score(res)
            with lock:
                study.tell(trial, val)
                res["score"] = val
                out.write(json.dumps(res) + "\n"); out.flush()
                best = study.best_trial
                print(f"trial {trial.number:4d} port {port} score {val:8.2f} elapsed {res.get('elapsed')} "
                      f"resp {res.get('respawns')} clear {res.get('min_clear')} | best {best.value:.2f} (#{best.number})",
                      flush=True)

    ts = [threading.Thread(target=worker, args=(p,)) for p in a.ports]
    [t.start() for t in ts]
    [t.join() for t in ts]
    print("BEST", study.best_value, json.dumps(study.best_params))


if __name__ == "__main__":
    main()
