"""Lowest fence clearances of a run log: python roar_racing/clear_report.py run.npz [line.npz] [--n 8]"""
import sys, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
f = sys.argv[1]
lf = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2].endswith(".npz") else os.path.join(HERE, "..", "ROAR_Competition", "competition_code_fast", "racing_line.npz")
d = np.load(f); a = d["data"]; c = list(d["cols"]); ln = np.load(lf)
idx = a[60:, c.index("idx")].astype(int); pos = a[60:, :2]
lat = np.einsum("ij,ij->i", pos - ln["center"][idx], ln["normals"][idx])
cl = np.minimum(ln["fence_left"][idx] - lat, lat - ln["fence_right"][idx])
side = np.where(ln["fence_left"][idx] - lat < lat - ln["fence_right"][idx], "L", "R")
seen = set()
for i in np.argsort(cl):
    k = idx[i] // 10
    if k in seen: continue
    seen.add(k)
    print(f"station {idx[i]:5d} clear {cl[i]:.3f} side {side[i]} v {a[60+i, 4]*3.6:.0f} km/h t {(60+i)*0.05:.1f}s")
    if len(seen) >= 8: break
