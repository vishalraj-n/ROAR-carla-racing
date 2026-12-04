"""Recompute the speed profile of an existing line file with given VehicleParams.

    python roar_racing/retime.py in.npz out.npz '{"a_lat_max": 36}'

Optional ``speed_offsets`` entries are [center_m, radius_m, delta_m/s] on the
closed centerline, with each delta tapering smoothly to zero at its radius.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import racing_line as rl  # noqa: E402


def speed_offset_array(center, offsets):
    """Sum compact raised-cosine bumps, including across the start/finish seam."""
    ds = np.linalg.norm(np.roll(center, -1, axis=0) - center, axis=1)
    station = np.r_[0.0, np.cumsum(ds[:-1])]
    length = ds.sum()
    out = np.zeros(len(center))
    for mid, radius, delta in offsets:
        if not np.all(np.isfinite([mid, radius, delta])) or not 0 < radius <= length / 2:
            raise ValueError("speed offsets require finite values and 0 < radius <= half a lap")
        dist = np.abs((station - mid + length / 2) % length - length / 2)
        inside = dist < radius
        out[inside] += delta * 0.5 * (1 + np.cos(np.pi * dist[inside] / radius))
    return out


def retime(src, dst, vp_dict):
    d = dict(np.load(src, allow_pickle=True))
    vp = rl.VehicleParams()
    vp_dict = dict(vp_dict)
    scales = vp_dict.pop("corner_scales", None)
    exps = vp_dict.pop("corner_exps", None)   # {corner index: ellipse exponent}
    offsets = vp_dict.pop("speed_offsets", None)
    brakes = vp_dict.pop("corner_brakes", None)   # {corner index: braking-decel multiplier on its approach}
    rsrc = vp_dict.pop("regions_src", None)   # line file whose curvature defines the corner regions
    hb_boost = vp_dict.pop("hb_boost", None)
    hb_span = vp_dict.pop("hb_span", 100)
    # reverse braking {"decel": m/s^2, "ranges": [[lo, hi], ...] stations (wrap ok)}: straight-line braking floor
    # in the profile, stored as rev_floor for the controller (rev_brake=1)
    rev = vp_dict.pop("rev", None)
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
    b_arr = None
    if brakes and any(float(x) != 1.0 for x in brakes.values()):
        b_arr = np.ones(len(kap))
        regs = rl.corner_regions(kap) if regions is None else regions
        for c, bs in brakes.items():
            a, b = regs[int(c)]
            L = (b - a) % len(kap) + 1
            for j in range(-80, L // 2):        # braking approach + corner entry
                b_arr[(a + j) % len(kap)] = float(bs)
    # hand-brake boost {corner: k}: braking decel x k on the straight approach [a - hb_span, a) of the
    # corner (where the controller engages the hand brake); stored as env_scale for the controller's envelope
    hb = hb_boost
    d.pop("env_scale", None)
    if hb and any(float(x) != 1.0 for x in hb.values()):
        regs = rl.corner_regions(kap) if regions is None else regions
        env = np.ones(len(kap))
        for c, k in hb.items():
            a, _ = regs[int(c)]
            for j in range(-int(hb_span), 0):
                env[(a + j) % len(kap)] = float(k)
        b_arr = env.copy() if b_arr is None else b_arr * env
        d["env_scale"] = env
    dv = speed_offset_array(d["center"], offsets) if offsets else None
    if dv is not None and not dv.any():
        dv = None  # all-zero offsets preserve the unmodified profile exactly
    floor = None
    d.pop("rev_floor", None)
    d.pop("rev_lock", None)
    if rev and float(rev.get("decel", 0)) > 0:
        from controller import station_mask
        n = len(kap)
        low = d["v"] ** 2 * np.abs(kap) < float(rev["alat_max"]) if rev.get("alat_max") else np.ones(n, bool)
        # the controller may LOCK (reverse) only where the next `tail` stations are also low-a_lat: after a lock the
        # car keeps braking for ~1 s (the clutch spins the heavy motor back up), and that tail must end before
        # turn-in. The profile floor covers lock stations + their tail. ranges: [lo, hi] or [lo, hi, decel].
        tail = int(rev.get("tail", 0))
        floor, lock_all = np.zeros(n), np.zeros(n, bool)
        for r in rev.get("ranges", [[0, n - 1]]):
            on = (station_mask(n, [r[:2]], ramp=0) > 0) & low
            lock = on.copy()
            for k in range(1, tail + 1):
                lock &= np.roll(on, -k)
            flo = lock.copy()
            for k in range(1, tail + 1):
                flo |= np.roll(lock, k)
            floor = np.maximum(floor, float(r[2] if len(r) > 2 else rev["decel"]) * flo)
            lock_all |= lock
        d["rev_floor"] = floor
        d["rev_lock"] = lock_all.astype(float)
    d["v"] = rl.speed_profile(kap, seg, vp, a_lat_arr=arr, e_arr=e_arr, cap_offsets=dv, brake_arr=b_arr,
                              brake_floor=floor)
    d["lap_time"] = rl.lap_time(d["v"], seg)
    np.savez(dst, **d)
    return d["lap_time"]


if __name__ == "__main__":
    print(retime(sys.argv[1], sys.argv[2], json.loads(sys.argv[3])))
