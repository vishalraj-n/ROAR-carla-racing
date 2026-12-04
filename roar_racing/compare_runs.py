"""Metre-by-metre comparison of two evaluate.py logs on a common centreline station.

    python roar_racing/compare_runs.py runs/a.npz runs/b.npz [--lap 2] [--step 50]
Prints cumulative time delta (b - a) and speeds/lateral offsets along the lap."""
import argparse, os
import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
LN = np.load(os.path.join(HERE, "..", "ROAR_Competition", "competition_code_fast", "racing_line.npz"))
C, NRM = LN["center"], LN["normals"]
SEG = np.linalg.norm(np.roll(C, -1, 0) - C, axis=1)
S = np.r_[0, np.cumsum(SEG)[:-1]]
LAPLEN = SEG.sum()
TREE = cKDTree(C)


def unwrap_station(P):
    idx = TREE.query(P)[1]
    s = S[idx]
    lap = np.cumsum(np.r_[0, np.diff(s) < -LAPLEN / 2])
    lat = np.einsum("ij,ij->i", P - C[idx], NRM[idx])
    return s + lap * LAPLEN, lat, idx


def load(f):
    d = np.load(f); a = d["data"]; c = list(d["cols"])
    s, lat, idx = unwrap_station(a[:, :2])
    s = np.maximum.accumulate(s)
    return dict(s=s, t=np.arange(len(s)) * 0.05, v=a[:, c.index("speed")], lat=lat, idx=idx,
                th=a[:, c.index("throttle")], br=a[:, c.index("brake")], st=a[:, c.index("steer")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--lap", type=int, default=2)
    ap.add_argument("--step", type=float, default=50)
    a = ap.parse_args()
    A, B = load(a.a), load(a.b)
    s0 = A["s"][0] + (a.lap - 1) * LAPLEN
    grid = np.arange(s0, s0 + LAPLEN, a.step)
    def at(R, key, g):
        u, i = np.unique(R["s"], return_index=True)
        return np.interp(g, u, R[key][i])
    tA, tB = at(A, "t", grid), at(B, "t", grid)
    d = (tB - tB[0]) - (tA - tA[0])
    print(f"lap length {LAPLEN:.1f} m; lap {a.lap}: A {tA[-1]-tA[0]:.2f}s B {tB[-1]-tB[0]:.2f}s (partial)")
    prev = 0
    for k, g in enumerate(grid):
        print(f"s={(g - s0):7.0f} st={int(TREE.query(at(A,'idx',[g])[0:1])[0]) if False else int(at(A,'idx',[g])[0]):5d} "
              f"vA={at(A,'v',[g])[0]*3.6:6.1f} vB={at(B,'v',[g])[0]*3.6:6.1f} "
              f"latA={at(A,'lat',[g])[0]:+5.1f} latB={at(B,'lat',[g])[0]:+5.1f} "
              f"dT(B-A)={d[k]:+6.2f} step={d[k]-prev:+5.2f}")
        prev = d[k]


if __name__ == "__main__":
    main()
