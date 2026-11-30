"""Move a racing line sideways at chosen stations, keeping its speed profile.

    python roar_racing/bump_line.py --src runs/lines/safe_a4.npz --vp runs/lines/safe_a4.vp.json \
        --bumps '[[1400, 20, -0.1]]' --out runs/lines/safe_a4_l1.npz [--retime]

Each bump is [station, radius in stations, metres (left +)], a raised cosine (corner_bo `_bumps`). The line,
alpha and curvature follow the new path. By default the speed profile `v` (and lap_time) stay those of --src:
where the car cannot reach the planned speed anyway (Lesmo 1 is power/scrub-limited at full throttle), a
retimed profile only lowers the target and costs ~3x more time (Lesmo-1 bump 0.1 m: +0.45 s/race retimed,
+0.1 s kept). --retime gives the retimed profile instead. Writes <out>.vp.json next to the line.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from corner_bo import Track  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--vp", required=True)
    ap.add_argument("--bumps", required=True, help="json [[station, radius, metres], ...] (left +)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--retime", action="store_true", help="retime the speed profile for the new path")
    a = ap.parse_args()
    vp = json.load(open(a.vp))
    tr = Track(a.src, vp)
    params = {"_bumps": json.loads(a.bumps)}
    tr.build(params, a.out)
    json.dump(tr.vp_for(params), open(a.out.replace(".npz", ".vp.json"), "w"), indent=1)
    src = np.load(a.src)
    if not a.retime:
        d = dict(np.load(a.out))
        d["v"], d["lap_time"] = src["v"], src["lap_time"]
        np.savez(a.out, **d)
    d = np.load(a.out)
    room = np.minimum(d["fence_left"] - d["alpha"], d["alpha"] - d["fence_right"])
    room0 = np.minimum(src["fence_left"] - src["alpha"], src["alpha"] - src["fence_right"])
    for c, r, m in params["_bumps"]:
        w = (np.arange(c - r, c + r + 1)) % len(room)
        print(f"bump at {c} (r {r}, {m:+.2f} m): centre-to-fence min {room0[w].min():.2f} -> {room[w].min():.2f} m")
    print(f"wrote {a.out} ({'retimed' if a.retime else 'speed profile of ' + os.path.basename(a.src)})")


if __name__ == "__main__":
    main()
