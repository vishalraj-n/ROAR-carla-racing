"""Per-corner section times of evaluate.py logs, to judge local changes (e.g. one corner's speed scale)
with much less noise than the 3-lap total.

Section c runs from `lead` stations before corner region c starts to `lead` stations before region
c+1 starts, i.e. braking zone + corner + the following straight (where the exit speed pays off).
The sections partition the lap, so their sum is the lap time.

    python roar_racing/section_times.py runs/a.npz [runs/b.npz ...] [--regions-src line.npz]
"""
import argparse
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import racing_line as rl  # noqa: E402


def boundaries(regions_src, lead=60):
    k, _ = rl.curvature_closed(np.load(regions_src)["line"])
    regs = rl.corner_regions(k)
    N = len(k)
    return [((a - lead) % N) for a, _ in regs], N


def section_times(log, bounds, N, dt=0.05):
    a = np.load(log)
    d, c = a["data"], list(a["cols"])
    idx = d[:, c.index("idx")].astype(int)
    lap = np.cumsum(np.r_[0, np.diff(idx) < -N // 2])
    order = np.argsort(bounds)
    b = np.array(bounds)[order]
    sec = np.searchsorted(b, idx, side="right") - 1        # -1 -> wraps to last section
    sec = np.where(sec < 0, len(b) - 1, sec)
    sec = order[sec]
    # a tick before the first boundary of lap k belongs to the last section of lap k-1
    lap_adj = lap - ((idx < b[0]) & (lap > 0)).astype(int) * 0
    T = np.zeros((lap.max() + 1, len(b)))
    np.add.at(T, (lap_adj, sec), dt)
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--regions-src", default=os.path.join(HERE, "..", "runs", "lines", "cm135_190_30.npz"))
    a = ap.parse_args()
    bnd, N = boundaries(a.regions_src)
    for f in a.logs:
        T = section_times(f, bnd, N)
        print(os.path.basename(f), "laps", T.shape[0], " ".join(f"{x:6.2f}" for x in T[1:3].sum(0)))


if __name__ == "__main__":
    main()
