"""Minimum-lap-time racing line (point-mass, closed loop) with CasADi/IPOPT.

    python roar_racing/min_time_line.py --a-lat 32 [--init runs/lines/xxx.npz] --out runs/lines/mt_32.npz

Decision variables per station i (stations = resampled centerline, ~2 m apart):
  n_i : lateral offset along the centerline normal, inside the fence corridor minus margin
  v_i : speed
Constraints: |v^2 kappa| <= a_lat, (v_{i+1}^2 - v_i^2)/(2 l_i) between -a_brk(v) and a_acc(v),
friction ellipse on (lateral, longitudinal). Objective: lap time sum 2 l_i/(v_i+v_{i+1})
+ small smoothness penalty on n. Output has the same fields as racing_line.py outputs.
"""
import argparse
import json
import os
import sys

import casadi as ca
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import racing_line as rl  # noqa: E402
from vehicle_model import accel_full_throttle, max_decel  # noqa: E402


def fit_poly(fn, deg, vmax=75.0):
    v = np.linspace(5, vmax, 200)
    return np.polyfit(v, fn(v), deg)


def solve(a_lat, margin=1.8, ds=2.0, brake_scale=0.9, acc_scale=1.0, w_smooth=1e-3, init=None,
          v_top=72.0, max_iter=3000, dkappa_max=0.0, yaw_acc_max=0.0, scrub=0.0, margin_lr=None):
    """dkappa_max: limit |d kappa / ds| (1/m^2); yaw_acc_max: limit |d(v*kappa)/dt| = |v^2 dkappa/ds| (rad/s^2)."""
    base = rl.build(ds=ds, margin=margin, params=rl.VehicleParams(a_lat_max=a_lat, brake_scale=brake_scale,
                                                                  acc_scale=acc_scale))
    c, nrm = base["center"], base["normals"]
    N = len(c)
    lo = base["fence_right"] + margin
    hi = base["fence_left"] - margin
    if margin_lr is not None:   # per-station margins (left, right), e.g. from crash_atlas
        ml = np.interp(np.arange(N), np.linspace(0, N - 1, len(margin_lr[0])), margin_lr[0])
        mr = np.interp(np.arange(N), np.linspace(0, N - 1, len(margin_lr[1])), margin_lr[1])
        lo = base["fence_right"] + mr
        hi = base["fence_left"] - ml
    if init is not None:
        n0 = np.interp(np.arange(N), np.arange(len(init["alpha"])), init["alpha"])
        v0 = np.interp(np.arange(N), np.arange(len(init["v"])), init["v"])
    else:
        n0, v0 = base["alpha"], base["v"]
    n0 = np.clip(n0, lo + 1e-3, hi - 1e-3)

    pa = fit_poly(lambda v: acc_scale * accel_full_throttle(v), 2)
    pb = fit_poly(lambda v: brake_scale * max_decel(v), 2)

    opti = ca.Opti()
    n = opti.variable(N)
    v = opti.variable(N)
    px = c[:, 0] + n * nrm[:, 0]
    py = c[:, 1] + n * nrm[:, 1]
    ip = list(range(1, N)) + [0]
    im = [N - 1] + list(range(N - 1))
    dx = px[ip] - px
    dy = py[ip] - py
    l = ca.sqrt(dx ** 2 + dy ** 2 + 1e-6)
    ax_, ay_ = px - px[im], py - py[im]          # p_i - p_{i-1}
    bx_, by_ = dx, dy                            # p_{i+1} - p_i
    la = ca.sqrt(ax_ ** 2 + ay_ ** 2 + 1e-6)
    lab = ca.sqrt((ax_ + bx_) ** 2 + (ay_ + by_) ** 2 + 1e-6)
    kappa = 2 * (ax_ * by_ - ay_ * bx_) / (la * l * lab)   # Menger curvature
    v_next = v[ip]
    a_long = (v_next ** 2 - v ** 2) / (2 * l)
    a_lt = v ** 2 * kappa
    acc_lim = pa[0] * v ** 2 + pa[1] * v + pa[2]
    brk_lim = pb[0] * v ** 2 + pb[1] * v + pb[2]

    T = ca.sum1(2 * l / (v + v_next))
    smooth = ca.sumsqr(n[ip] - 2 * n + n[im])
    opti.minimize(T + w_smooth * smooth)
    opti.subject_to(opti.bounded(lo, n, hi))
    opti.subject_to(opti.bounded(3.0, v, v_top))
    if scrub > 0:
        # cornering scrub drag ~ c1|a_lat| + c2 a_lat^2 (fit of vehicle_model.SCRUB_* tables)
        c1, c2 = 0.06634, 0.00407
        a_abs = ca.sqrt(a_lt ** 2 + 0.25)
        opti.subject_to(a_long <= acc_lim - scrub * (c1 * a_abs + c2 * a_lt ** 2))
    else:
        opti.subject_to(a_long <= acc_lim)
    opti.subject_to((a_lt / a_lat) ** 2 + (ca.fmin(a_long, 0) / brk_lim) ** 2 <= 1.0)
    if dkappa_max > 0 or yaw_acc_max > 0:
        dk = (kappa[ip] - kappa) / l
        if dkappa_max > 0:
            opti.subject_to(opti.bounded(-dkappa_max, dk, dkappa_max))
        if yaw_acc_max > 0:
            vm = 0.5 * (v + v_next)
            opti.subject_to(opti.bounded(-yaw_acc_max, vm ** 2 * dk, yaw_acc_max))
    opti.set_initial(n, n0)
    opti.set_initial(v, np.clip(v0, 3.5, v_top - 0.5))
    opti.solver("ipopt", {"print_time": False},
                {"max_iter": max_iter, "print_level": 3, "tol": 1e-6, "acceptable_tol": 1e-4,
                 "mu_strategy": "adaptive", "linear_solver": "mumps"})
    try:
        sol = opti.solve()
        nv, vv = sol.value(n), sol.value(v)
        status = "ok"
    except RuntimeError as e:
        nv, vv = opti.debug.value(n), opti.debug.value(v)
        status = f"not converged: {e}"
    line = c + nv[:, None] * nrm
    kap, seg = rl.curvature_closed(line)
    out = dict(base)
    out.update(alpha=nv, line=line, kappa=kap, ds=seg, v=vv, lap_time=rl.lap_time(vv, seg))
    return out, status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-lat", type=float, default=32.0)
    ap.add_argument("--margin", type=float, default=1.8)
    ap.add_argument("--brake-scale", type=float, default=0.9)
    ap.add_argument("--acc-scale", type=float, default=1.0)
    ap.add_argument("--smooth", type=float, default=1e-3)
    ap.add_argument("--init", default=None)
    ap.add_argument("--dkappa-max", type=float, default=0.0)
    ap.add_argument("--yaw-acc-max", type=float, default=0.0)
    ap.add_argument("--scrub", type=float, default=0.0)
    ap.add_argument("--margin-file", default=None, help="npz with margin_left/margin_right per station")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    init = dict(np.load(a.init)) if a.init else None
    mlr = None
    if a.margin_file:
        mf = np.load(a.margin_file)
        mlr = (mf["margin_left"], mf["margin_right"])
    out, status = solve(a.a_lat, a.margin, brake_scale=a.brake_scale, acc_scale=a.acc_scale,
                        w_smooth=a.smooth, init=init, dkappa_max=a.dkappa_max, yaw_acc_max=a.yaw_acc_max, scrub=a.scrub,
                        margin_lr=mlr)
    print("status:", status)
    print(f"min-time line: predicted lap {out['lap_time']:.2f}s, length {out['ds'].sum():.1f} m")
    np.savez(a.out, **{k: v for k, v in out.items() if k != "params"}, params=str(out.get("params")))
    print("saved", a.out)


if __name__ == "__main__":
    main()
