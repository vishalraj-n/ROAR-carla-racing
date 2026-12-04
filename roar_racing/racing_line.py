"""Offline racing-line + speed-profile generation for the ROAR Monza track.

Usage:
    python roar_racing/racing_line.py [--half-width 4.5] [--out roar_racing/racing_line.npz]

Pipeline:
  1. Resample the official centerline waypoints at uniform spacing (closed loop).
  2. Minimum-curvature line: choose lateral offsets a_i in [-hw, hw] along the
     centerline normals minimising sum ||second difference||^2 (bounded linear LSQ),
     re-linearised a few times.
  3. Speed profile: v_max from lateral grip, then forward (traction) / backward
     (braking) passes with a friction ellipse. Vehicle parameters live in
     VehicleParams and must be identified in the simulator (see sysid.py).
"""
import argparse
import os
from dataclasses import dataclass, asdict

import sys
import numpy as np
from scipy import sparse
from scipy.interpolate import splprep, splev


HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
DEFAULT_WP = os.path.join(ROOT, "ROAR_PY/roar_py_carla/roar_py_carla/assets/waypoints/Monza.npz")


@dataclass
class VehicleParams:
    a_lat_max: float = 9.0        # m/s^2, usable lateral acceleration (identify!)
    a_brake_max: float = 17.0     # m/s^2, braking decel cap (sysid: ~17.5 above 35 m/s)
    a_brake0: float = 9.0         # braking decel at v=0; a_brake(v)=min(a_brake0+a_brake1*v, a_brake_max)
    a_brake1: float = 0.17
    v_max: float = 72.0           # m/s, top speed cap (engine rev limit ~72.6)
    # traction-limited accel as a function of speed: a(v) = max(a0 - a1*v - a2*v^2, 0)
    a_acc0: float = 4.45          # sysid: full-throttle accel 4.2 @7 m/s -> 1.9 @66 m/s
    a_acc1: float = 0.039
    a_acc2: float = 0.0
    ellipse_exp: float = 2.0      # friction-ellipse exponent

    use_model: bool = True        # use identified tables in vehicle_model.py
    acc_scale: float = 1.0        # fraction of full-throttle accel assumed in the profile
    brake_scale: float = 0.9      # fraction of full-brake decel assumed in the profile
    scrub_scale: float = 0.0      # include cornering scrub drag (vehicle_model.scrub_decel) in the forward pass

    def a_acc(self, v):
        if self.use_model:
            from vehicle_model import accel_full_throttle
            return self.acc_scale * accel_full_throttle(v)
        return np.maximum(self.a_acc0 - self.a_acc1 * v - self.a_acc2 * v * v, 0.0)

    def a_brake(self, v):
        if self.use_model:
            from vehicle_model import max_decel
            return self.brake_scale * max_decel(v)
        return np.minimum(self.a_brake0 + self.a_brake1 * v, self.a_brake_max)


def resample_closed(xy, ds):
    """Uniformly resample a closed 2D polyline with a periodic smoothing spline."""
    pts = np.vstack([xy, xy[:1]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-3])
    pts = pts[keep]
    tck, u = splprep([pts[:, 0], pts[:, 1]], s=len(pts) * 0.05, per=True)
    # arc-length reparametrisation
    uu = np.linspace(0, 1, 20000, endpoint=False)
    x, y = splev(uu, tck)
    d = np.hypot(np.diff(np.append(x, x[0])), np.diff(np.append(y, y[0])))
    s = np.concatenate([[0], np.cumsum(d)])
    L = s[-1]
    n = int(round(L / ds))
    s_new = np.linspace(0, L, n, endpoint=False)
    u_new = np.interp(s_new, s, np.append(uu, 1.0))
    x, y = splev(u_new, tck)
    return np.stack([x, y], 1), L


def normals_closed(xy):
    t = np.roll(xy, -1, 0) - np.roll(xy, 1, 0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    return np.stack([-t[:, 1], t[:, 0]], 1)  # left normal


def curvature_closed(xy):
    d = np.linalg.norm(np.roll(xy, -1, 0) - xy, axis=1)
    h = np.arctan2(*(np.roll(xy, -1, 0) - np.roll(xy, 1, 0))[:, ::-1].T)
    dh = np.angle(np.exp(1j * (np.roll(h, -1) - np.roll(h, 1))))
    ds = d + np.roll(d, 1)
    return dh / ds, d


def min_curvature_line(center, half_width, iters=3, smooth_w=0.0, lower=None, upper=None):
    """Returns offsets alpha (N,) along center normals for the min-curvature line."""
    N = len(center)
    nrm = normals_closed(center)
    ii = np.arange(N)
    D2 = sparse.csr_matrix(
        (np.concatenate([np.ones(N), -2 * np.ones(N), np.ones(N)]),
         (np.concatenate([ii, ii, ii]), np.concatenate([(ii - 1) % N, ii, (ii + 1) % N]))),
        shape=(N, N))
    alpha = np.zeros(N)
    for _ in range(iters):
        # linearise around current line: q = c + alpha*n
        A = sparse.vstack([D2 @ sparse.diags(nrm[:, 0]), D2 @ sparse.diags(nrm[:, 1])]).tocsr()
        b = -np.concatenate([D2 @ center[:, 0], D2 @ center[:, 1]])
        if smooth_w > 0:  # optional regulariser on offset changes
            D1 = sparse.diags([-np.ones(N), np.ones(N - 1)], [0, 1], shape=(N, N)).tolil()
            D1[N - 1, 0] = 1
            A = sparse.vstack([A, smooth_w * D1.tocsr()]).tocsr()
            b = np.concatenate([b, np.zeros(N)])
        import osqp
        P = sparse.triu(2 * (A.T @ A)).tocsc()
        q = -2 * (A.T @ b)
        prob = osqp.OSQP()
        lo = -half_width * np.ones(N) if lower is None else lower
        hi = half_width * np.ones(N) if upper is None else upper
        prob.setup(P, q, sparse.identity(N, format="csc"), lo, hi, verbose=False, eps_abs=1e-7, eps_rel=1e-7,
                   max_iter=200000, polish=True)
        alpha = prob.solve().x
        break  # second differences on a fixed parameter grid are already linear in alpha
    return alpha, nrm


def corner_regions(kappa, thresh=0.004):
    """Contiguous high-curvature regions [(start, end), ...] (indices, may wrap)."""
    from scipy.ndimage import uniform_filter1d, maximum_filter1d
    N = len(kappa)
    ks = maximum_filter1d(uniform_filter1d(np.abs(kappa), 5, mode="wrap"), 31, mode="wrap")
    m = ks > thresh
    off = int(np.argmin(m))
    d = np.diff(np.concatenate([[0], np.roll(m, -off).astype(int), [0]]))
    st, en = np.where(d == 1)[0], np.where(d == -1)[0] - 1
    return [((a + off) % N, (b + off) % N) for a, b in zip(st, en)]


def corner_scale_array(kappa, scales, blend=30, regions=None):
    """Per-index multiplier: scales[c] inside corner c, smoothly blended to 1 outside.
    regions: fixed [(start, end), ...] (e.g. from the line the scales were tuned on)."""
    N = len(kappa)
    out = np.ones(N)
    for (a, b), sc in zip(corner_regions(kappa) if regions is None else regions, scales):
        L = (b - a) % N + 1
        for j in range(-blend, L + blend):
            i = (a + j) % N
            w = 1.0 if 0 <= j < L else 0.5 * (1 + np.cos(np.pi * (min(abs(j), abs(j - L + 1))) / blend))
            out[i] = out[i] * (1 - w) + sc * w if w < 1 else sc
    return out


def speed_profile(kappa, ds, p: VehicleParams, n_laps_wrap=2, a_lat_arr=None, e_arr=None,
                  cap_offsets=None, brake_arr=None, brake_floor=None):
    """Closed-loop forward/backward pass with optional per-station cap offsets in m/s.
    brake_arr: optional per-station multiplier on the braking deceleration (per-corner brake points).
    brake_floor: optional per-station minimum straight-line braking decel in m/s^2 (reverse braking)."""
    N = len(kappa)
    alat = np.full(N, p.a_lat_max) if a_lat_arr is None else np.asarray(a_lat_arr, dtype=float)
    v_lim = np.minimum(np.sqrt(alat / np.maximum(np.abs(kappa), 1e-6)), p.v_max)
    if cap_offsets is not None:
        v_lim = np.clip(v_lim + cap_offsets, 1.0, p.v_max)
    # friction-ellipse exponent: scalar, or per index (e.g. trail braking allowed only in some corners)
    e_arr = np.full(N, float(p.ellipse_exp)) if e_arr is None else np.asarray(e_arr, dtype=float)

    def lat_frac(v, k, i):
        return np.clip((v * v * abs(k)) / alat[i], 0, 1)

    # wrap around twice so the closed loop converges
    v = v_lim.copy()
    for _ in range(n_laps_wrap):
        for i in range(N):  # forward (acceleration)
            j = (i + 1) % N
            e = e_arr[i]
            avail = p.a_acc(v[i]) * (1 - lat_frac(v[i], kappa[i], i) ** e) ** (1 / e)
            if p.scrub_scale:
                from vehicle_model import scrub_decel
                avail = avail - p.scrub_scale * float(scrub_decel(v[i] * v[i] * kappa[i]))
            v[j] = min(v[j], np.sqrt(max(v[i] ** 2 + 2 * avail * ds[i], 1.0)))
    for _ in range(n_laps_wrap):
        for i in range(N - 1, -1, -1):  # backward (braking)
            j = (i - 1) % N
            e = e_arr[i]
            a_long = p.a_brake(v[i]) * (brake_arr[i] if brake_arr is not None else 1.0)
            if brake_floor is not None:
                a_long = max(a_long, float(brake_floor[i]))
            avail = a_long * (1 - lat_frac(v[i], kappa[i], i) ** e) ** (1 / e)
            v[j] = min(v[j], np.sqrt(v[i] ** 2 + 2 * avail * ds[j]))
    return v


def lap_time(v, ds):
    vm = 0.5 * (v + np.roll(v, -1))
    return float(np.sum(ds / np.maximum(vm, 0.1)))


GEOM_FILE = os.path.join(HERE, "track_geometry.npz")


def fence_bounds(center, nrm, geom_file=GEOM_FILE, lon_window=6.0):
    """Lateral offsets (left>0, right<0) of the nearest fence posts on each side of every
    centerline point. Fences = CARLA level bounding boxes (CityObjectLabel.Fences)."""
    from scipy.spatial import cKDTree
    F = np.load(geom_file)["fences"]
    N = len(center)
    t = np.roll(center, -1, 0) - np.roll(center, 1, 0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    tree = cKDTree(F[:, :2])
    left = np.full(N, np.nan); right = np.full(N, np.nan)
    for i in range(N):
        ids = tree.query_ball_point(center[i], 25)
        if not ids:
            continue
        d = F[ids, :2] - center[i]
        lon, lat = d @ t[i], d @ nrm[i]
        m = np.abs(lon) < lon_window
        lp, ln = lat[m & (lat > 0) & (lat < 15)], lat[m & (lat < 0) & (lat > -15)]
        if len(lp):
            left[i] = lp.min()
        if len(ln):
            right[i] = ln.max()
    idx = np.arange(N)
    for arr in (left, right):
        ok = ~np.isnan(arr)
        arr[~ok] = np.interp(idx[~ok], idx[ok], arr[ok], period=N)
    # conservative: neighbourhood min/max (posts are ~8 m apart, panels are chords)
    from scipy.ndimage import minimum_filter1d, maximum_filter1d
    left = minimum_filter1d(left, 5, mode="wrap")
    right = maximum_filter1d(right, 5, mode="wrap")
    return left, right


def build(wp_file=DEFAULT_WP, half_width=4.5, ds=2.0, params=None, smooth_w=0.0,
          margin=1.8, use_fences=True):
    """margin: distance kept between car CENTER and the fence line
    (= car half-width ~1.05 m + safety)."""
    params = params or VehicleParams()
    d = np.load(wp_file)
    raw = d["locations"]
    center, L = resample_closed(raw[:, :2], ds)
    # align index 0 with the official first waypoint (race start)
    i0 = np.argmin(np.linalg.norm(center - raw[0, :2], axis=1))
    center = np.roll(center, -i0, 0)
    nrm0 = normals_closed(center)
    if use_fences and os.path.exists(GEOM_FILE):
        left, right = fence_bounds(center, nrm0)
        lower, upper = right + margin, left - margin
    else:
        left, right = np.full(len(center), 6.0), np.full(len(center), -6.0)
        lower, upper = None, None
    alpha, nrm = min_curvature_line(center, half_width, smooth_w=smooth_w, lower=lower, upper=upper)
    line = center + alpha[:, None] * nrm
    kappa, seg = curvature_closed(line)
    v = speed_profile(kappa, seg, params)
    kc, segc = curvature_closed(center)
    vc = speed_profile(kc, segc, params)
    z = np.interp(np.arange(len(center)),
                  np.linspace(0, len(center), len(raw), endpoint=False), raw[:, 2])
    return dict(center=center, alpha=alpha, normals=nrm, line=line, z=z, kappa=kappa,
                fence_left=left, fence_right=right, margin=margin,
                ds=seg, v=v, lap_time=lap_time(v, seg), lap_time_center=lap_time(vc, segc),
                params=asdict(params), half_width=half_width)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--half-width", type=float, default=4.5)
    ap.add_argument("--ds", type=float, default=2.0)
    ap.add_argument("--out", default=os.path.join(HERE, "racing_line.npz"))
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--margin", type=float, default=1.8)
    ap.add_argument("--vehicle", default=None, help="JSON with VehicleParams fields")
    a = ap.parse_args()
    vp = VehicleParams()
    if a.vehicle:
        import json
        for k, v in json.load(open(a.vehicle)).items():
            setattr(vp, k, v)
    r = build(half_width=a.half_width, ds=a.ds, margin=a.margin, params=vp)
    print(f"line length {r['ds'].sum():.1f} m, points {len(r['line'])}")
    print(f"predicted lap: racing line {r['lap_time']:.2f}s  vs centerline {r['lap_time_center']:.2f}s "
          f"(params {r['params']})")
    print(f"min radius racing line {1/np.abs(r['kappa']).max():.1f} m, "
          f"centerline {1/np.abs(curvature_closed(r['center'])[0]).max():.1f} m")
    np.savez(a.out, **{k: v for k, v in r.items() if k != "params"}, params=str(r["params"]))
    print("saved", a.out)
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(18, 8))
        for key in ("fence_left", "fence_right"):
            e = r["center"] + r[key][:, None] * r["normals"]
            ax[0].plot(e[:, 0], e[:, 1], "k-", lw=0.5)
        sc = ax[0].scatter(r["line"][:, 0], r["line"][:, 1], c=r["v"], s=2, cmap="turbo")
        plt.colorbar(sc, ax=ax[0], label="v [m/s]")
        ax[0].set_aspect("equal")
        s = np.cumsum(r["ds"])
        ax[1].plot(s, r["v"])
        ax[1].set_xlabel("s [m]"); ax[1].set_ylabel("v [m/s]")
        out = a.out.replace(".npz", ".png")
        fig.savefig(out, dpi=110, bbox_inches="tight")
        print("plot", out)


if __name__ == "__main__":
    main()
