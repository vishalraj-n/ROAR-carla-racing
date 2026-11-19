"""Recompute the speed profile of an existing line file with given VehicleParams.

    python roar_racing/retime.py in.npz out.npz '{"a_lat_max": 36}'
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import racing_line as rl  # noqa: E402


def retime(src, dst, vp_dict):
    d = dict(np.load(src, allow_pickle=True))
    vp = rl.VehicleParams()
    vp_dict = dict(vp_dict)
    scales = vp_dict.pop("corner_scales", None)
    exps = vp_dict.pop("corner_exps", None)   # {corner index: ellipse exponent}
    rsrc = vp_dict.pop("regions_src", None)   # line file whose curvature defines the corner regions
    regions = None
    if rsrc:
        k0, _ = rl.curvature_closed(np.load(rsrc)["line"])
        regions = rl.corner_regions(k0)
    for k, v in vp_dict.items():
        setattr(vp, k, v)
    kap, seg = rl.curvature_closed(d["line"])
    d["kappa"], d["ds"] = kap, seg
    arr = None
    if scales is not None:
        arr = vp.a_lat_max * rl.corner_scale_array(kap, scales, regions=regions)
    e_arr = None
    if exps:
        e_arr = np.full(len(kap), float(vp.ellipse_exp))
        regs = rl.corner_regions(kap) if regions is None else regions
        for c, ex in exps.items():
            a, b = regs[int(c)]
            L = (b - a) % len(kap) + 1
            for j in range(-40, L):            # include the braking approach before the corner
                e_arr[(a + j) % len(kap)] = float(ex)
    d["v"] = rl.speed_profile(kap, seg, vp, a_lat_arr=arr, e_arr=e_arr)
    d["lap_time"] = rl.lap_time(d["v"], seg)
    np.savez(dst, **d)
    return d["lap_time"]


if __name__ == "__main__":
    print(retime(sys.argv[1], sys.argv[2], json.loads(sys.argv[3])))
