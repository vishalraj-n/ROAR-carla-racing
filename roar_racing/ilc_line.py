"""Iterative learning control on the reference line: shift the reference against the car's repeatable
tracking error so that the DRIVEN path converges to the planned line.

    python roar_racing/ilc_line.py ref.npz out.npz run1.npz [run2.npz ...] [--gamma 0.5] [--target plan.npz]

cte(s) = mean signed cross-track error (car left of the reference = +) at station s over all complete laps
after the launch (station unwrapped > 700). Update: alpha_ref <- alpha_ref - gamma * smooth(cte_to_target),
where the error is measured against --target's alpha (default: the reference itself, i.e. the first
iteration's plan). Speeds (v), ell/bk/residual arrays are kept; line and kappa are recomputed.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import racing_line as rl  # noqa: E402


def mean_lateral(logs, ln):
    """Mean lateral offset (left +, from the centreline) of the car per station, NaN where unseen."""
    N = len(ln["alpha"])
    acc, cnt = np.zeros(N), np.zeros(N)
    for f in logs:
        a = np.load(f)
        d, c = a["data"], list(a["cols"])
        idx = d[:, c.index("idx")].astype(int)
        lap = np.cumsum(np.r_[0, np.diff(idx) < -N // 2])
        u = idx + N * lap
        m = u > 700
        lat = np.einsum("ij,ij->i", d[:, :2] - ln["center"][idx], ln["normals"][idx])
        np.add.at(acc, idx[m], lat[m])
        np.add.at(cnt, idx[m], 1)
    out = np.full(N, np.nan)
    out[cnt > 0] = acc[cnt > 0] / cnt[cnt > 0]
    return out


def smooth_circ(x, sigma=4.0):
    N = len(x)
    x = x.copy()
    bad = np.isnan(x)
    if bad.any():   # fill gaps by circular interpolation
        good = np.where(~bad)[0]
        x[bad] = np.interp(np.where(bad)[0], good, x[good], period=N)
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    return np.convolve(np.r_[x[-r:], x, x[:r]], k, mode="same")[r:-r]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("out")
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--target", default=None, help="line whose alpha the driven path should match")
    ap.add_argument("--sigma", type=float, default=4.0)
    ap.add_argument("--fence-min", type=float, default=0.8, help="reference never closer than this to a fence")
    ap.add_argument("--max-step", type=float, default=0.6, help="m, max change per iteration")
    a = ap.parse_args()
    ln = dict(np.load(a.ref, allow_pickle=True))
    tgt = np.load(a.target)["alpha"] if a.target else ln.get("alpha_plan", ln["alpha"])
    driven = mean_lateral(a.logs, ln)
    err = smooth_circ(driven - tgt, a.sigma)
    step = np.clip(-a.gamma * err, -a.max_step, a.max_step)
    alpha = np.clip(ln["alpha"] + step, ln["fence_right"] + a.fence_min, ln["fence_left"] - a.fence_min)
    print(f"driven-vs-target error: rms {np.sqrt(np.nanmean((driven - tgt) ** 2)):.3f} m, "
          f"max {np.nanmax(np.abs(driven - tgt)):.2f} m; step rms {np.sqrt(np.mean(step ** 2)):.3f}")
    ln.setdefault("alpha_plan", tgt)
    ln["alpha_plan"] = tgt
    ln["alpha"] = alpha
    ln["line"] = ln["center"] + alpha[:, None] * ln["normals"]
    kap, seg = rl.curvature_closed(ln["line"])
    ln["kappa"], ln["ds"] = kap, seg
    np.savez(a.out, **ln)
    print("saved", a.out)


if __name__ == "__main__":
    main()
