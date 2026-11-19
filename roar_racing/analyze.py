"""Analyse an evaluate.py log: lap splits, worst tracking-error spots, speed tracking.

    python roar_racing/analyze.py runs/xyz.npz [--line runs/lines/foo.npz] [--plot]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--line", default=os.path.join(HERE, "racing_line.npz"))
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--top", type=int, default=8)
    a = ap.parse_args()
    d = np.load(a.log)
    data, cols = d["data"], list(d["cols"])
    col = {c: data[:, i] for i, c in enumerate(cols)}
    print("result:", d["result"])
    ov = json.loads(str(d["overrides"]))
    if ov.get("_line"):
        a.line = ov["_line"]
    r = np.load(a.line)
    idx = col["idx"].astype(int)
    N = len(r["line"])
    # lap splits: index wraps from high to low
    wraps = np.where(np.diff(idx) < -N // 2)[0]
    t = np.arange(len(idx)) * 0.05
    starts = np.concatenate([[0], wraps + 1])
    ends = np.concatenate([wraps + 1, [len(idx)]])
    print("lap splits:", [round((e - s) * 0.05, 2) for s, e in zip(starts, ends)])
    cte = col["cte"]
    # fence clearance of car centre (lateral offset from centerline)
    c, n = r["center"], r["normals"]
    pos = np.stack([col["x"], col["y"]], 1)
    lat = np.einsum("ij,ij->i", pos - c[idx], n[idx])
    clear_l = r["fence_left"][idx] - lat
    clear_r = lat - r["fence_right"][idx]
    clear = np.minimum(clear_l, clear_r)
    print(f"min fence clearance (car centre): {clear.min():.2f} m (contact at ~1.08)")
    verr = col["speed"] - col["v_tgt"]
    print(f"speed err: mean {np.nanmean(verr):.2f}  overspeed>2m/s steps {(verr > 2).sum()}  underspeed<-2 steps {(verr < -2).sum()}")
    order = np.argsort(-np.abs(cte))
    shown = []
    print("worst tracking spots (idx, |cte|, v, v_tgt, kappa, clearance):")
    for k in order:
        if any(abs(idx[k] - s) < 30 for s in shown):
            continue
        shown.append(idx[k])
        print(f"  idx {idx[k]:5d} cte {cte[k]:+.2f} v {col['speed'][k]:.1f} vt {col['v_tgt'][k]:.1f} "
              f"R {1/max(abs(r['kappa'][idx[k]]),1e-4):.0f}m clear {clear[k]:.2f} steer {col['steer'][k]:+.2f}")
        if len(shown) >= a.top:
            break
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(3, 1, figsize=(18, 10), sharex=True)
        ax[0].plot(t, col["speed"], label="v"); ax[0].plot(t, col["v_tgt"], label="v_tgt"); ax[0].legend()
        ax[1].plot(t, cte, label="cte"); ax[1].plot(t, clear, label="fence clearance"); ax[1].axhline(1.08, c="r"); ax[1].legend()
        ax[2].plot(t, col["throttle"], label="throttle"); ax[2].plot(t, col["brake"], label="brake"); ax[2].plot(t, col["steer"], label="steer"); ax[2].legend()
        out = a.log.replace(".npz", ".png")
        fig.savefig(out, dpi=80, bbox_inches="tight")
        print("plot", out)


if __name__ == "__main__":
    main()
