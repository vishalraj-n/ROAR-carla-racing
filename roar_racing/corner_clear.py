"""Fence clearance of the car's CORNERS (not its centre): a drifting car (10-20 deg body slip) swings
its rear corner out much further than the centre-based clearance shows.

    python roar_racing/corner_clear.py run1.npz run2.npz ... [--line runs/lines/X.npz] [--top 5]
Prints, per run, the lowest corner clearances (one per 10-station bucket, after the first 3 s).
"""
import argparse
import os
import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
HALF_L, HALF_W = 2.35, 0.93          # tesla.model3 bounding box half extents (m)


def corner_clearance(log, ln, tree=None):
    """(clearance per step = min over the 4 corners, station of the closest corner)."""
    tree = tree or cKDTree(ln["center"])
    a = np.load(log)
    d, c = a["data"], list(a["cols"])
    x, y, yaw = d[:, 0], d[:, 1], d[:, c.index("yaw")]
    cs, ss = np.cos(yaw), np.sin(yaw)
    best = np.full(len(d), np.inf)
    st = np.zeros(len(d), dtype=int)
    for lx, ly in [(HALF_L, HALF_W), (HALF_L, -HALF_W), (-HALF_L, HALF_W), (-HALF_L, -HALF_W)]:
        P = np.c_[x + lx * cs - ly * ss, y + lx * ss + ly * cs]
        k = tree.query(P)[1]
        lat = np.einsum("ij,ij->i", P - ln["center"][k], ln["normals"][k])
        cl = np.minimum(ln["fence_left"][k] - lat, lat - ln["fence_right"][k])
        upd = cl < best
        best[upd], st[upd] = cl[upd], k[upd]
    best[:60] = np.inf
    return best, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--line", default=os.path.join(HERE, "..", "runs", "lines", "bo5_top5.npz"))
    ap.add_argument("--top", type=int, default=5)
    a = ap.parse_args()
    ln = np.load(a.line)
    tree = cKDTree(ln["center"])
    for f in a.logs:
        cl, st = corner_clearance(f, ln, tree)
        seen, out = set(), []
        for i in np.argsort(cl):
            if not np.isfinite(cl[i]) or st[i] // 10 in seen:
                continue
            seen.add(st[i] // 10)
            out.append(f"{st[i]}:{cl[i]:.2f}")
            if len(out) >= a.top:
                break
        print(os.path.basename(f), " ".join(out))


if __name__ == "__main__":
    main()
