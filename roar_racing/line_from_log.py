"""Build a line file from a driven trajectory (evaluate.py log): lateral offset of the
driven path at each centreline station of a template line file, lightly smoothed.

    python roar_racing/line_from_log.py log.npz template.npz out.npz [--lap 2] [--sigma 3]
"""
import argparse, os, sys
import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import racing_line as rl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log"); ap.add_argument("template"); ap.add_argument("out")
    ap.add_argument("--lap", type=int, default=2)
    ap.add_argument("--sigma", type=float, default=3.0, help="gaussian smoothing (stations)")
    a = ap.parse_args()
    T = dict(np.load(a.template, allow_pickle=True))
    C, NRM = T["center"], T["normals"]
    P = np.load(a.log)["data"][:, :2]
    # pick one lap of the driven path: ticks between the lap-th and (lap+1)-th passes of station 0
    d0 = np.linalg.norm(P - C[0], axis=1)
    passes = [i for i in range(1, len(P) - 1) if d0[i] < 12 and d0[i] <= d0[i - 1] and d0[i] <= d0[i + 1]]
    passes = [p for k, p in enumerate(passes) if k == 0 or p - passes[k - 1] > 200]
    seg = P[passes[a.lap - 1]:passes[a.lap] + 1]
    # dense polyline -> lateral offset at each station = intersection with the station normal
    dense = np.concatenate([np.linspace(seg[i], seg[i + 1], 6, endpoint=False) for i in range(len(seg) - 1)])
    from scipy.spatial import cKDTree
    tr = cKDTree(dense)
    _, j = tr.query(C)
    alpha = np.einsum("ij,ij->i", dense[j] - C, NRM)
    alpha = gaussian_filter1d(alpha, a.sigma, mode="wrap")
    line = C + alpha[:, None] * NRM
    kap, sg = rl.curvature_closed(line)
    T.update(alpha=alpha, line=line, kappa=kap, ds=sg)
    np.savez(a.out, **T)
    print("saved", a.out, "length %.1f m" % sg.sum(), "|alpha| max %.2f" % np.abs(alpha).max())


if __name__ == "__main__":
    main()
