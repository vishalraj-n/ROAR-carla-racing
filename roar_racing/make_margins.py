"""Per-station, per-side line margins from runs/crash_atlas.npz.

margin_side(s) = max(m0, q30(crash clearance on that side within +-W stations) + pad), if >= kmin crashes
    python roar_racing/make_margins.py --m0 1.35 --pad 0.3 --out runs/margins_x.npz
"""
import argparse
import numpy as np
from scipy.ndimage import gaussian_filter1d

ap = argparse.ArgumentParser()
ap.add_argument("--m0", type=float, default=1.35)
ap.add_argument("--pad", type=float, default=0.3)
ap.add_argument("--win", type=int, default=20)
ap.add_argument("--kmin", type=int, default=3)
ap.add_argument("--cap", type=float, default=2.2)
ap.add_argument("--out", required=True)
a = ap.parse_args()
A = np.load("runs/crash_atlas.npz"); FL, FR = A["fence_left"], A["fence_right"]; N = len(FL)
cr = A["crashes"]; i = cr[:, 0].astype(int); l = cr[:, 1]
clL, clR = FL[i] - l, l - FR[i]
left = clL < clR
out = {}
for name, sel, cl in (("margin_left", left, clL), ("margin_right", ~left, clR)):
    m = np.full(N, a.m0)
    ii, cc = i[sel], cl[sel]
    for s in range(N):
        d = np.abs(((ii - s + N // 2) % N) - N // 2)
        near = cc[d <= a.win]
        if len(near) >= a.kmin:
            m[s] = max(a.m0, min(a.cap, np.percentile(near, 30) + a.pad))
    out[name] = gaussian_filter1d(m, 6, mode="wrap")
np.savez(a.out, **out)
for k, v in out.items():
    print(a.out, k, "mean %.2f max %.2f frac>m0+0.1: %.2f" % (v.mean(), v.max(), np.mean(v > a.m0 + 0.1)))
