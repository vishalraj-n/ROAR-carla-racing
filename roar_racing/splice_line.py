"""Splice the lateral offsets of line B into line A over a station range (cosine blend at the ends).

    python roar_racing/splice_line.py A.npz B.npz out.npz START END [--blend 8]
"""
import argparse
import numpy as np
import racing_line as rl


def splice(A, B, a, b, blend=8):
    N = len(A["alpha"])
    w = np.zeros(N)
    for j in range(a - blend, b + blend + 1):
        i = j % N
        if a <= j <= b:
            w[i] = 1.0
        else:
            dist = (a - j) if j < a else (j - b)
            w[i] = 0.5 * (1 + np.cos(np.pi * dist / blend))
    out = dict(A)
    al = (1 - w) * A["alpha"] + w * B["alpha"]
    line = A["center"] + al[:, None] * A["normals"]
    kap, seg = rl.curvature_closed(line)
    out.update(alpha=al, line=line, kappa=kap, ds=seg)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("A"); ap.add_argument("B"); ap.add_argument("out")
    ap.add_argument("start", type=int); ap.add_argument("end", type=int)
    ap.add_argument("--blend", type=int, default=8)
    x = ap.parse_args()
    A = dict(np.load(x.A, allow_pickle=True)); B = dict(np.load(x.B, allow_pickle=True))
    np.savez(x.out, **splice(A, B, x.start, x.end, x.blend))


def shift(A, a, b, delta, blend=15):
    """Add a lateral offset delta (left +) over stations [a, b] with cosine ramps of `blend` stations."""
    N = len(A["alpha"])
    al = np.array(A["alpha"], float)
    for j in range(a - blend, b + blend + 1):
        if a <= j <= b:
            w = 1.0
        else:
            dist = (a - j) if j < a else (j - b)
            w = 0.5 * (1 + np.cos(np.pi * dist / blend))
        al[j % N] += w * delta
    out = dict(A)
    line = A["center"] + al[:, None] * A["normals"]
    kap, seg = rl.curvature_closed(line)
    out.update(alpha=al, line=line, kappa=kap, ds=seg)
    return out
