"""Remove short-wavelength wiggles from a min-time line while staying inside the same corridor.

    python roar_racing/smooth_line.py in.npz out.npz [--margin-file runs/margins_135_190.npz]
                                      [--w-jerk 1.0] [--lam 300] [--vpow 2]

Why: the min-time solver presses the line against the per-station margin bound, and that bound
follows the (wiggly) fence estimate, so on the straights the line has ~30 m-wavelength curvature
ripple of +-0.003 1/m = +-10..15 m/s^2 of lateral acceleration at 200 km/h. The point-mass solver
does not pay for it; the car does (scrub drag + steering chatter).

QP in the lateral offsets n (positions are linear in n):
    min  w_jerk * sum_i (v_i^vpow * |D3 P|_i / ds^3)^2  +  lam * sum_i (n_i - n0_i)^2
    s.t. lo_i <= n_i <= hi_i                         (same bounds as the min-time solve)
D3 P ~ d(kappa)/ds * ds^3, so the first term is the (speed-weighted) rate of curvature change:
a constant-radius corner costs nothing, a ripple costs a lot, and the speed weighting makes it act
mostly on the fast sections.
"""
import argparse
import json

import casadi as ca
import numpy as np

import racing_line as rl


def smooth(d, margin_lr, margin=1.2, w_jerk=1.0, lam=300.0, vpow=2.0, vref=50.0, mask_v=0.0):
    c, nrm = d["center"], d["normals"]
    N = len(c)
    lo = d["fence_right"] + margin
    hi = d["fence_left"] - margin
    if margin_lr is not None:
        ml = np.interp(np.arange(N), np.linspace(0, N - 1, len(margin_lr[0])), margin_lr[0])
        mr = np.interp(np.arange(N), np.linspace(0, N - 1, len(margin_lr[1])), margin_lr[1])
        lo = d["fence_right"] + mr
        hi = d["fence_left"] - ml
    n0 = np.clip(d["alpha"], lo, hi)
    v = np.asarray(d["v"], float)
    ds = float(np.mean(d["ds"]))
    wv = (v / vref) ** vpow
    if mask_v > 0:            # only smooth where the line is fast (straights / fast kinks)
        wv = wv * (v > mask_v)
    opti = ca.Opti()
    n = opti.variable(N)
    px = c[:, 0] + n * nrm[:, 0]
    py = c[:, 1] + n * nrm[:, 1]
    i1 = [(i + 1) % N for i in range(N)]
    im = [(i - 1) % N for i in range(N)]
    # linearised curvature: kappa_i ~ (D2 P_i . N0_i) / ds_i^2 with N0 the left normal of the input
    # line; d kappa / ds then penalises curvature *change* only (a constant-radius arc is free)
    L0 = c + n0[:, None] * nrm
    t0 = np.roll(L0, -1, 0) - np.roll(L0, 1, 0)
    t0 /= np.linalg.norm(t0, axis=1, keepdims=True)
    N0 = np.stack([-t0[:, 1], t0[:, 0]], 1)
    h = 0.5 * (np.linalg.norm(np.roll(L0, -1, 0) - L0, axis=1) + np.linalg.norm(L0 - np.roll(L0, 1, 0), axis=1))
    kx = (px[i1] - 2 * px + px[im]) * ca.DM(N0[:, 0] / h ** 2) + (py[i1] - 2 * py + py[im]) * ca.DM(N0[:, 1] / h ** 2)
    dk = (kx[i1] - kx) / ds
    J = w_jerk * ca.sumsqr(ca.DM(wv * vref ** 2) * dk)
    J = J + lam * ca.sumsqr(n - n0)
    opti.minimize(J)
    opti.subject_to(opti.bounded(lo, n, hi))
    opti.set_initial(n, n0)
    opti.solver("ipopt", {"print_time": False}, {"print_level": 0, "max_iter": 500, "tol": 1e-8})
    sol = opti.solve()
    nv = np.asarray(sol.value(n)).ravel()
    out = dict(d)
    line = c + nv[:, None] * nrm
    kap, seg = rl.curvature_closed(line)
    out.update(alpha=nv, line=line, kappa=kap, ds=seg)
    return out


def roughness(d):
    from scipy.ndimage import uniform_filter1d
    k = d["kappa"]
    hp = k - uniform_filter1d(k, 25, mode="wrap")
    return float(np.sqrt(np.mean((d["v"] ** 2 * hp) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--margin-file", default=None)
    ap.add_argument("--margin", type=float, default=1.2)
    ap.add_argument("--w-jerk", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=300.0)
    ap.add_argument("--vpow", type=float, default=2.0)
    ap.add_argument("--mask-v", type=float, default=0.0)
    a = ap.parse_args()
    d = dict(np.load(a.src, allow_pickle=True))
    mlr = None
    if a.margin_file:
        mf = np.load(a.margin_file)
        mlr = (mf["margin_left"], mf["margin_right"])
    out = smooth(d, mlr, a.margin, a.w_jerk, a.lam, a.vpow, mask_v=a.mask_v)
    dn = out["alpha"] - d["alpha"]
    print(json.dumps(dict(rough_before=roughness(d), rough_after=roughness(dict(out, v=d["v"])),
                          max_shift=float(np.abs(dn).max()), rms_shift=float(np.sqrt(np.mean(dn ** 2))),
                          length_before=float(d["ds"].sum()), length_after=float(out["ds"].sum()))))
    np.savez(a.dst, **out)


if __name__ == "__main__":
    main()
