"""Classical racing controller: precomputed racing line + speed profile,
adaptive pure-pursuit lateral control, model-inverse longitudinal control.

Pure numpy, no simulator dependency, so it can be unit-tested offline and
reused unchanged as racing_controller.py in the multi-file submission folders.

Conventions (ROAR_PY coordinates, as delivered by the location / rpy sensors):
  * position (x, y) in metres, yaw = rpy[2] in radians.
  * The official baseline uses steer = -k * heading_error, i.e. a positive
    (left, CCW) heading error needs a NEGATIVE CARLA steer command. STEER_SIGN
    encodes this.
"""
from dataclasses import dataclass, field
import numpy as np

from lqr_lateral import LQRLateral
from vehicle_model import inverse as long_inverse, ACTUATOR_LAG_S, max_decel, accel_full_throttle

STEER_SIGN = -1.0
ACCEL_TAU = 0.18  # seconds, filter on finite-difference speed


# CARLA tesla.model3 steering curve: (speed km/h, multiplier on max_steer_angle)
STEER_CURVE_KMH = np.array([0.0, 20.0, 60.0, 120.0])
STEER_CURVE_MUL = np.array([1.0, 0.9, 0.8, 0.7])


def steer_scale(speed_mps):
    return float(np.interp(speed_mps * 3.6, STEER_CURVE_KMH, STEER_CURVE_MUL))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


@dataclass
class ControllerParams:
    wheelbase: float = 2.875           # Tesla Model 3 (CARLA), metres
    max_steer_rad: float = np.deg2rad(70.0)  # front-wheel angle at |steer|=1 (identify!)
    # pure pursuit lookahead: L = clip(la_base + la_gain * v, la_min, la_max)
    la_base: float = 4.0
    la_gain: float = 0.35
    la_min: float = 6.0
    la_max: float = 40.0
    curv_ff_gain: float = 0.0          # extra feedforward from path curvature at car
    steer_rate_limit: float = 0.0      # max |d steer| per step (0 = off)
    # longitudinal: a_des = a_ff(profile) + kv * (v_ref - v), inverted through the identified model
    speed_scale: float = 1.0           # global multiplier on the speed profile
    speed_preview_s: float = 0.05      # extra preview beyond the actuator lag
    lag_s: float = ACTUATOR_LAG_S
    kv: float = 1.5                    # m/s^2 per m/s of speed error
    brake_horizon: float = 150.0       # safety envelope horizon (m)
    env_brake_frac: float = 0.95       # envelope assumes this fraction of max decel
    a_des_offset: float = 0.0          # bias on desired accel (tuning knob)
    # combined slip: cap positive accel by a friction ellipse on the current lateral demand
    ellipse_alat: float = 0.0          # m/s^2 lateral capacity used for the cap (0 = off)
    ellipse_min_frac: float = 0.0      # always allow this fraction of full-throttle accel
    # the cap reads the path curvature this far ahead (s, times speed) instead of at the car: the
    # throttle acts ~0.2 s late, so a previewed cap releases earlier on exits and engages earlier on entries
    ellipse_preview_s: float = 0.0
    ellipse_exp: float = 2.0           # cap shape: frac = (1 - (a_lat/ell)^n)^(1/n); 2 = friction ellipse
    # hand brake (official action) on top of the brake during hard straight-line braking: engaged while
    # brake >= hb_min_brake, |steer| <= hb_max_steer and speed >= hb_min_speed (hb_min_brake 0 = off)
    # slip countersteer (LQR mode): delta += beta_k * sign(beta) * max(0, |beta| - beta_dead) [rad per rad]
    # (beta < 0 = nose inside a left turn = oversteer -> steer right; a saturated rear axle makes extra slip
    # pure drag, so holding beta small should keep the cornering force with less scrub)
    beta_k: float = 0.0
    beta_dead: float = 0.0             # deg
    beta_sat: float = 0.0              # deg: >0 saturates the countersteer input, beta -> beta_sat*tanh(beta/beta_sat)
    beta_k2: float = 0.0               # extra quadratic countersteer: delta += beta_k2 * sign(beta) * beta_rad^2
    beta_kd: float = 0.0               # slip-rate damping: delta += beta_kd * d(beta)/dt [rad per rad/s], low-passed
    beta_kd_lpf: float = 0.5
    beta_a: float = 0.0                # m: use the front-axle slip direction beta + beta_a*r/u instead of beta
    k_r_lqr: float = 0.0               # LQR mode: delta += k_r_lqr * (yaw_rate - u*kappa)  [rad per rad/s]
    hb_min_brake: float = 0.0
    hb_max_steer: float = 0.05
    hb_min_speed: float = 20.0
    # hand-brake turn: hand brake on while the car is in stations [hbt_s0, hbt_s1) above hbt_min_speed (s1 <= s0 = off)
    hbt_s0: int = 0
    hbt_s1: int = 0
    hbt_min_speed: float = 25.0
    throttle_snap: float = 0.0         # throttle at or above this -> 1.0 (0 = off)
    # straight snap: above snap_v (m/s), with planned lateral accel <= snap_alat (here and snap_preview_s
    # ahead), |beta| <= 3 deg and a positive accel request -> throttle 1.0 (the model inverse saturates
    # near top speed at ~0.98, and engine braking makes those 2 % expensive). snap_v 0 = off
    snap_v: float = 0.0
    snap_alat: float = 2.0
    snap_preview_s: float = 0.5
    snap_a: float = 0.0
    # traction control on the body slip angle beta = atan2(vy, vx): above tc_beta0 (deg) the
    # positive accel cap falls linearly by tc_gain (fraction of full-throttle accel per degree),
    # down to tc_amin m/s^2 (near-neutral; throttle 0 is a strong brake in this car)
    tc_beta0: float = 0.0              # 0 = off
    tc_gain: float = 0.1
    tc_amin: float = 0.0
    # use the measured lateral accel u*r in the friction-ellipse cap as well as the planned one
    ellipse_measured: int = 0
    # yaw-rate damping: delta += k_yaw * (v*kappa_path - yaw_rate)   [rad per rad/s]
    k_yaw: float = 0.0
    course_blend: float = 0.0          # 0: pure pursuit w.r.t. heading, 1: w.r.t. velocity direction
    # lateral mode: "pp" (pure pursuit) or "lqr" (speed-scheduled LQR on identified dynamic bicycle)
    lat_mode: str = "pp"
    lqr_q1: float = 1.0                # lateral error
    lqr_q2: float = 0.0                # lateral error rate
    lqr_q3: float = 4.0                # heading error
    lqr_q4: float = 0.0                # heading error rate
    lqr_r: float = 40.0                # steering effort
    lqr_preview_s: float = 0.05        # curvature preview for the feedforward
    start_blend_m: float = 120.0       # blend from the spawn offset onto the line over this distance
    # CARLA's automatic gearbox idles ~1.5 s in neutral on a standing start; one control tick with
    # reverse=1 makes it engage 1st gear immediately (measured: moving at 0.3 s instead of 1.5 s)
    launch_reverse_ticks: int = 1
    # Reverse braking (default off; rules gray area, see README): reverse=1 while still rolling forward makes
    # CARLA's drivetrain brake at ~19-21 m/s2 (reverse alone) / ~27 m/s2 (reverse + full brake) with no actuator
    # lag, vs ~12-17 m/s2 for the brake alone. Active only where the line file's rev_floor > 0.
    rev_brake: int = 0
    rev_env_frac: float = 0.9      # braking envelope uses max(normal decel, rev_env_frac * rev_floor[idx])
    rev_on: float = 1.0            # engage when the requested decel exceeds rev_on * normal full-brake decel
    rev_min_speed: float = 10.0    # m/s
    rev_max_beta: float = 5.0      # deg body slip above which reverse is not used
    rev_max_alat: float = 10.0     # m/s2 measured lateral accel (|speed * yaw rate|) above which it is not used
    rev_unlock_ticks: int = 2      # brake released this many ticks after reverse ends (locked wheels spin up)
    # (reverse + held brake locks the driven wheels: ~27 m/s2 sliding decel until the brake is released)
    yaw_kappa_preview_s: float = 0.1
    respawn_recovery: int = 1          # after a teleport: brake to rest with straight wheels, then relaunch
    search_window: int = 60            # path index search window (points)
    # the solver's line has point-to-point curvature noise (Menger curvature on a 2 m grid); the LQR
    # uses kappa in its feedforward and in e2_dot = r - u*kappa, so the noise shows up as tick-to-tick
    # steering chatter (+-0.1 on straights) -> scrub drag. Smooth kappa over this window (m, 0 = off).
    kappa_smooth_m: float = 0.0
    steer_lpf: float = 0.0             # steer = a*last + (1-a)*new (0 = off)
    yaw_rate_lpf: float = 0.0          # same filter on the measured yaw rate
    # learned residual (RL): a policy maps rl_features() to 3 numbers in [-1, 1], low-passed by rl_lpf:
    # [0] lateral shift of the reference (left +, x rl_off_m metres), [1] target-speed scale 1 + rl_v*a,
    # [2] throttle-cap scale exp(rl_cap*a). Only active when a policy (or a fixed rl_action) is set.
    rl_off_m: float = 0.5
    rl_v: float = 0.03
    rl_cap: float = 0.25
    rl_lpf: float = 0.7
    # fence guard for the residual's reference shift (0 = off): the shifted reference may not come closer than
    # rl_fence_min metres (car centre) to either fence over the next rl_fence_look stations; where the line
    # itself is closer than that, the policy cannot shift toward that fence at all (hairpin approach 2702-2740)
    rl_fence_min: float = 0.0
    rl_fence_look: int = 20
    # after a start or respawn the policy stays off until the car passes this station above 20 m/s, exactly
    # like training (rl_env drives from rest to its handover station 300 with the normal controller): the
    # standing launch is a state the policy never saw (0 = act from the first tick)
    rl_start_idx: int = 300


def station_mask(n, ranges, ramp=20):
    """Per-station 0..1 mask for the RL residual: 1 inside the [lo, hi] station ranges (lo > hi wraps past
    the line's end), linear ramps of `ramp` stations on both sides, 0 elsewhere."""
    m = np.zeros(n)
    k = np.arange(n)
    for lo, hi in ranges:
        span = (hi - lo) % n
        d_in = (k - lo) % n                                   # stations after lo
        inside = d_in <= span
        m[inside] = 1.0
        before = np.minimum((lo - k) % n, (k - hi) % n)       # distance to the range when outside
        r = np.clip(1.0 - before / max(ramp, 1), 0.0, 1.0)
        m = np.maximum(m, np.where(inside, 1.0, r))
    return m


class NumpyPolicy:
    """Deterministic SAC actor exported to .npz (W0,b0,W1,b1,...,Wmu,bmu): tanh(mu(relu(...relu(x))))."""

    def __init__(self, path):
        d = np.load(path)
        n = len([k for k in d.files if k.startswith("W") and k[1:].isdigit()])
        self.layers = [(d[f"W{k}"], d[f"b{k}"]) for k in range(n)]
        self.mu = (d["Wmu"], d["bmu"])
        self.clip = float(d["mu_clip"]) if "mu_clip" in d.files else None   # gSDE actors clip the mean

    def __call__(self, x):
        h = np.asarray(x, dtype=np.float32)
        for W, b in self.layers:
            h = np.maximum(W @ h + b, 0.0)
        m = self.mu[0] @ h + self.mu[1]
        if self.clip is not None:
            m = np.clip(m, -self.clip, self.clip)
        return np.tanh(m)


class RacingController:
    def __init__(self, line_xy, v_profile, kappa=None, params: ControllerParams = None, ell_scale=None,
                 env_scale=None):
        self.p = params or ControllerParams()
        # optional per-station multiplier on ellipse_alat (per-corner throttle cap in curves)
        self.ell_scale = None if ell_scale is None else np.asarray(ell_scale, dtype=float)
        # optional per-station multiplier on the envelope's braking decel (hand-brake approaches)
        self.env_scale = None if env_scale is None else np.asarray(env_scale, dtype=float)
        # optional per-station multipliers on the LQR steady-state feedforward and on its feedback term
        self.ff_scale = None
        self.fb_scale = None
        self.ell_exp = None     # optional per-station cap exponent (overrides ellipse_exp)
        self.bk_scale = None    # optional per-station multiplier on beta_k
        # optional learned linear steering residual, per-station weights (line arrays w_r, w_e1, w_e2):
        # delta += w_r*(yaw_rate - u*kappa) + w_e1*e1 + w_e2*e2   [rad per rad/s, per m, per rad]
        self.w_r = None
        self.w_e1 = None
        self.w_e2 = None
        self.xy = np.asarray(line_xy, dtype=float)
        self.N = len(self.xy)
        seg = np.linalg.norm(np.roll(self.xy, -1, 0) - self.xy, axis=1)
        self.seg = seg
        self.s = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
        self.L = float(seg.sum())
        self.v_ref = np.asarray(v_profile, dtype=float)
        self.brake_residual = None  # optional per-station correction to the accel request (m/s^2)
        self.rev_floor = None       # optional per-station reverse-braking decel floor (m/s^2, 0 = not here)
        self._rev_unlock = 0
        self.rev_lock = None        # optional per-station 0/1: where reverse may lock (default: wherever rev_floor > 0)
        self.accel_residual = None
        self._previous_speed = None
        self._recent_accel = 0.0
        self.kappa = np.zeros(self.N) if kappa is None else np.asarray(kappa, dtype=float)
        self.idx = None
        self.int_err = 0.0
        self.last_steer = 0.0
        self.last_yaw = None
        d = np.roll(self.xy, -1, 0) - np.roll(self.xy, 1, 0)
        self.heading = np.arctan2(d[:, 1], d[:, 0])
        self._lqr = None
        self._lqr_key = None
        self._blend = None   # (start s, initial lateral offset)
        self._launch_left = None
        # learned residual (see ControllerParams.rl_*): rl_policy(features) -> action, or a fixed rl_action
        # set from outside each tick (training); rl_mask (per station, 0..1) scales the action
        self.rl_policy = None
        self.rl_action = None
        self.rl_mask = None
        self.rl_a = np.zeros(3)
        self._rl_armed = False  # see ControllerParams.rl_start_idx
        self.alpha = None       # line offset from the centreline and fence offsets (line file arrays)
        self.fence_l = None
        self.fence_r = None
        self._last_thr = 0.0
        self._last_brk = 0.0

    # ------------------------------------------------------------------ path
    def localize(self, pos):
        if self.idx is None:
            self.idx = int(np.argmin(np.linalg.norm(self.xy - pos, axis=1)))
            self._start_blend(pos)
            return self.idx
        w = self.p.search_window
        cand = (self.idx + np.arange(-5, w)) % self.N
        d = np.linalg.norm(self.xy[cand] - pos, axis=1)
        j = int(np.argmin(d))
        if d[j] > 20.0:  # lost (e.g. after respawn): global search
            self.idx = int(np.argmin(np.linalg.norm(self.xy - pos, axis=1)))
            self._start_blend(pos)
        else:
            self.idx = int(cand[j])
        return self.idx

    def _start_blend(self, pos):
        self._blend = (float(self.s[self.idx]), self.cross_track_error(pos, self.idx))
        self._launch_left = int(self.p.launch_reverse_ticks)  # (re)arm the launch trick
        self._rl_armed = False                                  # policy off until rl_start_idx again
        # forget pre-teleport state: the yaw jump would otherwise read as a huge yaw rate and the
        # LQR would answer with full lock -> immediate re-crash -> respawn loop
        self.last_yaw = None
        self.last_steer = 0.0
        self._previous_speed = None
        self._recent_accel = 0.0

    def _check_teleport(self, pos, speed, dt):
        """Respawn = position jump that the current speed cannot explain (the official runner moves
        the car back to the start, sometimes only a few metres, and steps the world 20 times)."""
        last = getattr(self, "_last_pos", None)
        self._last_pos = pos.copy()
        if last is None or self.idx is None:
            return
        if np.linalg.norm(pos - last) > max(2.5, 2.5 * speed * dt + 1.0):
            self.idx = int(np.argmin(np.linalg.norm(self.xy - pos, axis=1)))
            self._start_blend(pos)
            self.n_teleports = getattr(self, "n_teleports", 0) + 1
            # The runner keeps applying our pre-crash command during its 20 respawn ticks, so the car
            # can arrive moving and spun. Stop it with straight wheels first (that is also the command
            # a further respawn would replay), then relaunch from rest.
            self._recover = True

    def ref_offset(self, idx):
        """Lateral offset (left +) of the reference from the line, decaying smoothly to 0."""
        if self._blend is None or self.p.start_blend_m <= 0:
            return 0.0
        ds = (self.s[idx] - self._blend[0]) % self.L
        if ds >= self.p.start_blend_m:
            self._blend = None
            return 0.0
        w = 0.5 * (1 + np.cos(np.pi * ds / self.p.start_blend_m))
        return self._blend[1] * w

    def point_ahead(self, idx, dist):
        """Index of the path point ~dist metres ahead of idx."""
        target_s = self.s[idx] + dist
        k = int(np.searchsorted(self.s, target_s % self.L))
        return k % self.N

    def cross_track_error(self, pos, idx):
        a = self.xy[idx]
        b = self.xy[(idx + 1) % self.N]
        t = (b - a) / max(np.linalg.norm(b - a), 1e-6)
        r = pos - a
        return float(t[0] * r[1] - t[1] * r[0])  # + = left of path

    def _smoothed_kappa(self):
        w = self.p.kappa_smooth_m
        if w <= 0:
            return self.kappa
        if getattr(self, "_ks_key", None) != w:
            n = max(1, int(round(w / float(np.mean(self.seg)))))
            n += (n + 1) % 2                      # odd window, centred
            k = np.ones(n) / n
            ext = np.concatenate([self.kappa[-n:], self.kappa, self.kappa[:n]])
            self._ks = np.convolve(ext, k, mode="same")[n:-n]
            self._ks_key = w
        return self._ks

    # ------------------------------------------------------- learned residual
    RL_PREVIEW_S = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)

    def _peek_idx(self, pos):
        """localize() without changing any state."""
        if self.idx is None:
            return int(np.argmin(np.linalg.norm(self.xy - pos, axis=1)))
        cand = (self.idx + np.arange(-5, self.p.search_window)) % self.N
        d = np.linalg.norm(self.xy[cand] - pos, axis=1)
        j = int(np.argmin(d))
        if d[j] > 20.0:
            return int(np.argmin(np.linalg.norm(self.xy - pos, axis=1)))
        return int(cand[j])

    def rl_features(self, pos, yaw, speed, vel=None, dt=0.05):
        """Policy input (31 floats). Pure: reads but never changes controller state, so the training
        environment and step() see exactly the same numbers."""
        pos = np.asarray(pos[:2], dtype=float)
        idx = self._peek_idx(pos)
        c, s = np.cos(yaw), np.sin(yaw)
        vel = np.array([c, s]) * speed if vel is None else np.asarray(vel[:2], dtype=float)
        u = c * vel[0] + s * vel[1]
        vy = -s * vel[0] + c * vel[1]
        beta = float(np.arctan2(vy, max(u, 1.0))) if speed > 5.0 else 0.0
        yr = 0.0 if self.last_yaw is None else wrap(yaw - self.last_yaw) / dt
        cte = self.cross_track_error(pos, idx)
        e2 = wrap(yaw - self.heading[idx])
        look = [self.point_ahead(idx, max(u, 5.0) * t) for t in self.RL_PREVIEW_S]
        kap = self.kappa[look] * 30.0
        dv = (self.p.speed_scale * self.v_ref[look] - speed) / 20.0
        if self.alpha is not None and self.fence_l is not None:
            lat = self.alpha[idx] + cte
            fl, fr = (self.fence_l[idx] - lat) / 5.0, (lat - self.fence_r[idx]) / 5.0
        else:
            fl = fr = 1.0
        return np.concatenate([[speed / 70.0, vy / 10.0, yr, 2.0 * beta, cte / 2.0, 5.0 * e2, fl, fr],
                               kap, dv, [self.last_steer, self._last_thr, self._last_brk], self.rl_a,
                               [self._recent_accel / 10.0]]).astype(np.float32)

    def _rl_step(self, pos, yaw, speed, vel, dt):
        """-> (reference shift m, speed scale, cap scale); neutral when no policy/action is set."""
        if self.rl_policy is None and self.rl_action is None:
            return 0.0, 1.0, 1.0
        idx = self._peek_idx(np.asarray(pos[:2], dtype=float))
        if self.p.rl_start_idx > 0 and not self._rl_armed:
            if self.p.rl_start_idx <= idx < self.p.rl_start_idx + 200 and speed > 20.0:
                self._rl_armed = True
            else:
                self.rl_a = np.zeros(3)
                return 0.0, 1.0, 1.0
        if self.rl_action is not None:
            raw = np.asarray(self.rl_action, dtype=float)
        else:
            raw = np.asarray(self.rl_policy(self.rl_features(pos, yaw, speed, vel, dt)), dtype=float)
        raw = np.clip(raw, -1.0, 1.0)
        if self.rl_mask is not None:
            raw = raw * float(self.rl_mask[idx])
        self.rl_a = self.p.rl_lpf * self.rl_a + (1.0 - self.p.rl_lpf) * raw
        a = self.rl_a
        off = self.p.rl_off_m * a[0]
        if self.p.rl_fence_min > 0 and self.alpha is not None and self.fence_l is not None:
            w = (idx + np.arange(self.p.rl_fence_look + 1)) % self.N
            room_l = float(np.min(self.fence_l[w] - self.alpha[w]))
            room_r = float(np.min(self.alpha[w] - self.fence_r[w]))
            off = min(off, max(0.0, room_l - self.p.rl_fence_min))
            off = max(off, -max(0.0, room_r - self.p.rl_fence_min))
        return off, 1.0 + self.p.rl_v * a[1], float(np.exp(self.p.rl_cap * a[2]))

    # --------------------------------------------------------------- control
    def step(self, pos, yaw, speed, dt=0.05, vel=None):
        p = self.p
        pos = np.asarray(pos[:2], dtype=float)
        rl_off, rl_vs, rl_cs = self._rl_step(pos, yaw, speed, vel, dt)
        self._check_teleport(pos, speed, dt)
        idx = self.localize(pos)
        if getattr(self, "_recover", False) and self.p.respawn_recovery:
            if speed > 0.5:
                self.last_yaw = yaw
                return 0.0, 0.0, 1.0, dict(idx=idx, v_tgt=0.0, cte=self.cross_track_error(pos, idx), lookahead=0.0,
                                           reverse=0, a_req=0.0, a_des=0.0, beta=0.0, recovering=1)
            self._recover = False
            self._start_blend(pos)   # re-arm the launch and re-blend from where the car stopped

        yaw_rate = 0.0 if self.last_yaw is None else wrap(yaw - self.last_yaw) / dt
        self.last_yaw = yaw
        if p.yaw_rate_lpf > 0:
            yr0 = getattr(self, "_yr_f", None)
            yaw_rate = yaw_rate if yr0 is None else p.yaw_rate_lpf * yr0 + (1 - p.yaw_rate_lpf) * yaw_rate
            self._yr_f = yaw_rate
        kap = self._smoothed_kappa()
        L_la = 0.0
        beta_deg = 0.0
        if vel is not None and speed > 5.0:
            c0, s0 = np.cos(yaw), np.sin(yaw)
            beta_deg = float(np.degrees(np.arctan2(-s0 * vel[0] + c0 * vel[1], c0 * vel[0] + s0 * vel[1])))
        if p.lat_mode == "lqr":
            key = (p.lqr_q1, p.lqr_q2, p.lqr_q3, p.lqr_q4, p.lqr_r)
            if self._lqr_key != key:
                self._lqr = LQRLateral(q=key[:4], r=key[4], dt=dt)
                self._lqr_key = key
            if vel is None:
                vel = np.array([np.cos(yaw), np.sin(yaw)]) * speed
            c, sn = np.cos(yaw), np.sin(yaw)
            u = max(c * vel[0] + sn * vel[1], 3.0)
            vy = -sn * vel[0] + c * vel[1]
            e1 = self.cross_track_error(pos, idx) - self.ref_offset(idx) - rl_off
            e2 = wrap(yaw - self.heading[idx])
            e1d = vy + u * np.sin(e2)
            e2d = yaw_rate - u * kap[idx]
            kff = kap[self.point_ahead(idx, u * p.lqr_preview_s)]
            delta = self._lqr.delta(u, e1, e1d, e2, e2d, kff,
                                    ff=1.0 if self.ff_scale is None else float(self.ff_scale[idx]),
                                    fb=1.0 if self.fb_scale is None else float(self.fb_scale[idx]))
            b_eff = beta_deg + (np.degrees(p.beta_a * yaw_rate / u) if p.beta_a else 0.0)
            if p.beta_sat > 0:
                b_eff = p.beta_sat * float(np.tanh(b_eff / p.beta_sat))
            if p.beta_k and abs(b_eff) > p.beta_dead:
                bk = p.beta_k * (1.0 if self.bk_scale is None else float(self.bk_scale[idx]))
                delta += bk * np.sign(b_eff) * np.radians(abs(b_eff) - p.beta_dead)
            if p.beta_k2 or p.beta_kd:
                sc = 1.0 if self.bk_scale is None else float(self.bk_scale[idx])
                br = np.radians(beta_deg)
                delta += p.beta_k2 * sc * np.sign(br) * br * br
                b0 = getattr(self, "_beta_prev", None)
                rate = 0.0 if b0 is None else (br - b0) / dt
                self._beta_prev = br
                rf = getattr(self, "_beta_rate_f", 0.0)
                rf = p.beta_kd_lpf * rf + (1.0 - p.beta_kd_lpf) * rate
                self._beta_rate_f = rf
                delta += p.beta_kd * sc * rf
            if p.k_r_lqr:
                delta += p.k_r_lqr * (yaw_rate - u * kap[idx])
            if self.w_r is not None:
                delta += float(self.w_r[idx]) * (yaw_rate - u * kap[idx])
            if self.w_e1 is not None:
                delta += float(self.w_e1[idx]) * e1
            if self.w_e2 is not None:
                delta += float(self.w_e2[idx]) * e2
        else:
            # ---- lateral: pure pursuit
            L_la = float(np.clip(p.la_base + p.la_gain * speed, p.la_min, p.la_max))
            ti = self.point_ahead(idx, L_la)
            off = self.ref_offset(idx) if self._blend is not None else 0.0
            if off:
                t_ = self.xy[(ti + 1) % self.N] - self.xy[ti]
                t_ = t_ / max(np.linalg.norm(t_), 1e-6)
                ds_ = (self.s[ti] - self._blend[0]) % self.L
                w_ = 0.5 * (1 + np.cos(np.pi * min(ds_, self.p.start_blend_m) / self.p.start_blend_m))
                tgt = self.xy[ti] + self._blend[1] * w_ * np.array([-t_[1], t_[0]])
            else:
                tgt = self.xy[ti]
            dx, dy = tgt - pos
            ref_ang = yaw
            if p.course_blend > 0 and vel is not None and speed > 3.0:
                course = float(np.arctan2(vel[1], vel[0]))
                ref_ang = yaw + p.course_blend * wrap(course - yaw)
            alpha = wrap(np.arctan2(dy, dx) - ref_ang)
            ld = max(np.hypot(dx, dy), 1e-3)
            delta = np.arctan2(2.0 * p.wheelbase * np.sin(alpha), ld)
            if p.curv_ff_gain:
                delta += p.curv_ff_gain * np.arctan(p.wheelbase * self.kappa[idx])
            if p.k_yaw:
                kp_i = self.point_ahead(idx, speed * p.yaw_kappa_preview_s)
                r_des = speed * self.kappa[kp_i]
                delta += p.k_yaw * (r_des - yaw_rate)
        steer = STEER_SIGN * delta / (p.max_steer_rad * steer_scale(speed))
        if p.steer_lpf > 0:
            steer = p.steer_lpf * self.last_steer + (1 - p.steer_lpf) * steer
        if p.steer_rate_limit > 0:
            steer = float(np.clip(steer, self.last_steer - p.steer_rate_limit,
                                  self.last_steer + p.steer_rate_limit))
        steer = float(np.clip(steer, -1.0, 1.0))
        self.last_steer = steer

        # ---- longitudinal
        look = max(speed, 1.0) * (p.lag_s + p.speed_preview_s)
        j = self.point_ahead(idx, look)
        j1 = (j + 1) % self.N
        sc = p.speed_scale * rl_vs
        v_tgt = sc * self.v_ref[j]
        a_ff = sc * sc * (self.v_ref[j1] ** 2 - self.v_ref[j] ** 2) / (2 * max(self.seg[j], 1e-3))
        a_des = a_ff + p.kv * (v_tgt - speed) + p.a_des_offset
        if self.brake_residual is not None:
            a_des += self.brake_residual[idx]
        a_residual = 0.0
        if self._previous_speed is not None:
            a_meas = (speed - self._previous_speed) / dt
            self._recent_accel += dt / (ACCEL_TAU + dt) * (a_meas - self._recent_accel)
            if self.accel_residual is not None and not self._launch_left:
                a_residual = self.accel_residual.correction(idx, v_tgt - speed, self._recent_accel)
                a_des += a_residual
        else:
            a_meas = np.nan
        self._previous_speed = speed
        a_pre_limits = a_des
        # safety envelope: highest speed from which env_brake_frac*max braking still meets
        # the profile at every point within the horizon (lag-compensated distance)
        if not hasattr(self, "_mean_seg"):
            self._mean_seg = float(np.mean(self.seg))
        m = int(p.brake_horizon / self._mean_seg) + 1
        jj = (idx + 1 + np.arange(m)) % self.N
        d = np.maximum(np.cumsum(self.seg[(idx + np.arange(m)) % self.N]) - speed * p.lag_s, 0.0)
        v_ah = sc * self.v_ref[jj]
        a_b = p.env_brake_frac * float(max_decel(speed))
        if self.env_scale is not None:
            a_b *= self.env_scale[idx]
        rev_here = bool(p.rev_brake and self.rev_floor is not None and self.rev_floor[idx] > 0)
        if rev_here:
            a_b = max(a_b, p.rev_env_frac * float(self.rev_floor[idx]))
        v_env = float(np.min(np.sqrt(v_ah ** 2 + 2 * a_b * d)))
        a_req = 0.0
        if speed > v_env:
            a_req = a_b + p.kv * (speed - v_env)
            a_des = min(a_des, -a_req)
        if p.ellipse_alat > 0 and a_des > 0:
            ic = self.point_ahead(idx, speed * p.ellipse_preview_s) if p.ellipse_preview_s > 0 else idx
            a_lat = speed * speed * abs(self.kappa[ic])
            if p.ellipse_measured:
                a_lat = max(a_lat, abs(speed * yaw_rate))
            ell = p.ellipse_alat * rl_cs * (self.ell_scale[ic] if self.ell_scale is not None else 1.0)
            x = min(1.0, a_lat / ell)
            n_exp = p.ellipse_exp if self.ell_exp is None else float(self.ell_exp[ic])
            if n_exp == 2.0:
                frac = np.sqrt(1.0 - x * x)
            else:
                frac = (1.0 - x ** n_exp) ** (1.0 / n_exp)
            cap = float(accel_full_throttle(speed)) * max(frac, p.ellipse_min_frac)
            a_des = min(a_des, cap)
        if p.tc_beta0 > 0 and a_des > p.tc_amin and abs(beta_deg) > p.tc_beta0:
            frac = max(0.0, 1.0 - p.tc_gain * (abs(beta_deg) - p.tc_beta0))
            a_des = min(a_des, max(p.tc_amin, float(accel_full_throttle(speed)) * frac))
        throttle, brake = long_inverse(speed, a_des)
        throttle = float(np.clip(throttle, 0.0, 1.0))
        if p.throttle_snap > 0 and throttle >= p.throttle_snap:
            throttle = 1.0
        if p.snap_v > 0 and speed >= p.snap_v and a_des > p.snap_a and abs(beta_deg) <= 3.0:
            ia = self.point_ahead(idx, speed * p.snap_preview_s)
            if speed * speed * max(abs(self.kappa[idx]), abs(self.kappa[ia])) <= p.snap_alat:
                throttle = 1.0
        brake = float(np.clip(brake, 0.0, 1.0))
        reverse = 0
        lock_ok = rev_here and (self.rev_lock is None or self.rev_lock[idx] > 0)
        if (lock_ok and speed >= p.rev_min_speed and abs(beta_deg) <= p.rev_max_beta and not self._launch_left
                and abs(speed * yaw_rate) <= p.rev_max_alat and -a_des > p.rev_on * float(max_decel(speed))):
            reverse, throttle, brake = 1, 0.0, 1.0
            self._rev_unlock = int(p.rev_unlock_ticks)
        elif self._rev_unlock > 0:
            self._rev_unlock -= 1
            brake = 0.0
        if self._launch_left and speed < 0.5:
            reverse = 1
            self._launch_left -= 1
            throttle, brake = 1.0, 0.0
        elif self._launch_left and speed >= 0.5:
            self._launch_left = 0
        hand_brake = int(p.hb_min_brake > 0 and brake >= p.hb_min_brake and abs(steer) <= p.hb_max_steer
                         and speed >= p.hb_min_speed
                         and self.env_scale is not None and self.env_scale[idx] > 1.0)   # only on boosted approaches
        if p.hbt_s1 > p.hbt_s0 and p.hbt_s0 <= idx < p.hbt_s1 and speed >= p.hbt_min_speed:
            hand_brake = 1
        self._last_thr, self._last_brk = throttle, brake
        info = dict(idx=idx, v_tgt=v_tgt, cte=self.cross_track_error(pos, idx), lookahead=L_la, reverse=reverse,
                    hand_brake=hand_brake,
                    a_req=a_req, a_des=a_des, beta=beta_deg, a_meas=a_meas, a_residual=a_residual,
                    a_pre_limits=a_pre_limits, v_env=v_env)
        return throttle, steer, brake, info
