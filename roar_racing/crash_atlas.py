"""Empirical track boundary from logged runs.

For every evaluate.py log (runs/sweeps/*.npz, runs/*.npz):
  * runs that ended in a respawn with abort_on_respawn: the last logged pose is the crash point
  * any tick with 0 < collision impulse: a contact (scrape) point
For each event we record the centreline station and the signed lateral offset of the car centre,
and its clearance to our fence model. Output: runs/crash_atlas.npz with per-station empirical
"closest safe" offsets (from clean runs) and "contact" offsets.
    python roar_racing/crash_atlas.py
"""
import glob, json, os
import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LN = np.load(os.path.join(ROOT, "runs", "lines", "mty4_38.npz"))
C, NRM, FL, FR = LN["center"], LN["normals"], LN["fence_left"], LN["fence_right"]
N = len(C)
TREE = cKDTree(C)


def station_lat(P):
    _, idx = TREE.query(P)
    lat = np.einsum("ij,ij->i", P - C[idx], NRM[idx])
    return idx, lat


def main():
    files = sorted(glob.glob(os.path.join(ROOT, "runs", "sweeps", "*.npz"))) + sorted(glob.glob(os.path.join(ROOT, "runs", "*.npz")))
    crashes, contacts = [], []
    # envelope of positions actually driven without any contact, per station (min / max lateral)
    safe_lo = np.full(N, np.inf); safe_hi = np.full(N, -np.inf)
    n_clean = 0
    for f in files:
        try:
            d = np.load(f, allow_pickle=False)
            a = d["data"]; cols = list(d["cols"]); res = json.loads(str(d["result"]))
        except Exception:
            continue
        if len(a) < 100:
            continue
        P = a[:, :2]
        col = a[:, cols.index("collision")]
        idx, lat = station_lat(P)
        # respawns show up as teleports (>30 m jump between ticks): the pose before is the crash point
        jumps = np.where(np.linalg.norm(np.diff(P, axis=0), axis=1) > 30.0)[0]
        for j in jumps:
            if j > 60:
                crashes.append((idx[j], lat[j], a[j, cols.index("speed")]))
        if res.get("respawns", 0) and res["respawns"] > 0 and res.get("elapsed") is None and len(a) > 80 \
                and (len(jumps) == 0 or jumps[-1] < len(a) - 5):
            crashes.append((idx[-1], lat[-1], a[-1, cols.index("speed")]))
        for i in np.where(col > 0)[0]:
            if i > 60:
                contacts.append((idx[i], lat[i], col[i]))
        if res.get("respawns", 0) == 0 and res.get("elapsed") is not None and not np.any(col[60:] > 0):
            n_clean += 1
            np.minimum.at(safe_lo, idx[60:], lat[60:])
            np.maximum.at(safe_hi, idx[60:], lat[60:])
    crashes = np.array(crashes); contacts = np.array(contacts)
    print(f"files {len(files)} crashes {len(crashes)} contacts {len(contacts)} clean runs {n_clean}")
    np.savez(os.path.join(ROOT, "runs", "crash_atlas.npz"), crashes=crashes, contacts=contacts,
             safe_lo=safe_lo, safe_hi=safe_hi, fence_left=FL, fence_right=FR)
    # report: clearance of crash points to the fence model, by side
    for name, ev in (("crash", crashes), ("contact", contacts)):
        if not len(ev):
            continue
        i = ev[:, 0].astype(int); l = ev[:, 1]
        cl = np.minimum(FL[i] - l, l - FR[i])
        side = np.where(FL[i] - l < l - FR[i], "L", "R")
        print(f"{name}: fence-model clearance at event: p10 {np.percentile(cl,10):.2f} p50 {np.percentile(cl,50):.2f} p90 {np.percentile(cl,90):.2f}")
        hist = np.bincount(i // 100, minlength=N // 100 + 1)
        top = np.argsort(hist)[::-1][:8]
        print("   hotspots (station/100: count):", [(int(t) * 100, int(hist[t])) for t in top])
    # safe envelope: closest-to-fence points actually driven in clean runs
    ok = np.isfinite(safe_lo)
    clL = FL - safe_hi; clR = safe_lo - FR
    print(f"clean-run closest approach to fence model: left min {np.nanmin(np.where(ok, clL, np.nan)):.2f} right min {np.nanmin(np.where(ok, clR, np.nan)):.2f}")


if __name__ == "__main__":
    main()
