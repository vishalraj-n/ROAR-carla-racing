"""Classical racing controller: precomputed racing line + speed profile,
adaptive pure-pursuit lateral control, model-inverse longitudinal control.

Pure numpy, no simulator dependency, so it can be unit-tested offline and
reused unchanged inside competition_code/submission.py.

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
    yaw_kappa_preview_s: float = 0.1
    respawn_recovery: int = 1          # after a teleport: brake to rest with straight wheels, then relaunch
    search_window: int = 60            # path index search window (points)
    # the solver's line has point-to-point curvature noise (Menger curvature on a 2 m grid); the LQR
    # uses kappa in its feedforward and in e2_dot = r - u*kappa, so the noise shows up as tick-to-tick
    # steering chatter (+-0.1 on straights) -> scrub drag. Smooth kappa over this window (m, 0 = off).
    kappa_smooth_m: float = 0.0
    steer_lpf: float = 0.0             # steer = a*last + (1-a)*new (0 = off)
    yaw_rate_lpf: float = 0.0          # same filter on the measured yaw rate


class RacingController:
    def __init__(self, line_xy, v_profile, kappa=None, params: ControllerParams = None):
        self.p = params or ControllerParams()
        self.xy = np.asarray(line_xy, dtype=float)
        self.N = len(self.xy)
        seg = np.linalg.norm(np.roll(self.xy, -1, 0) - self.xy, axis=1)
        self.seg = seg
        self.s = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
        self.L = float(seg.sum())
        self.v_ref = np.asarray(v_profile, dtype=float)
        self.brake_residual = None  # optional per-station correction to the accel request (m/s^2)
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

    # --------------------------------------------------------------- control
    def step(self, pos, yaw, speed, dt=0.05, vel=None):
        p = self.p
        pos = np.asarray(pos[:2], dtype=float)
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
            e1 = self.cross_track_error(pos, idx) - self.ref_offset(idx)
            e2 = wrap(yaw - self.heading[idx])
            e1d = vy + u * np.sin(e2)
            e2d = yaw_rate - u * kap[idx]
            kff = kap[self.point_ahead(idx, u * p.lqr_preview_s)]
            delta = self._lqr.delta(u, e1, e1d, e2, e2d, kff)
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
        sc = p.speed_scale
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
        v_env = float(np.min(np.sqrt(v_ah ** 2 + 2 * a_b * d)))
        a_req = 0.0
        if speed > v_env:
            a_req = a_b + p.kv * (speed - v_env)
            a_des = min(a_des, -a_req)
        if p.ellipse_alat > 0 and a_des > 0:
            a_lat = speed * speed * abs(self.kappa[idx])
            if p.ellipse_measured:
                a_lat = max(a_lat, abs(speed * yaw_rate))
            frac = np.sqrt(max(0.0, 1.0 - (a_lat / p.ellipse_alat) ** 2))
            cap = float(accel_full_throttle(speed)) * max(frac, p.ellipse_min_frac)
            a_des = min(a_des, cap)
        if p.tc_beta0 > 0 and a_des > p.tc_amin and abs(beta_deg) > p.tc_beta0:
            frac = max(0.0, 1.0 - p.tc_gain * (abs(beta_deg) - p.tc_beta0))
            a_des = min(a_des, max(p.tc_amin, float(accel_full_throttle(speed)) * frac))
        throttle, brake = long_inverse(speed, a_des)
        throttle = float(np.clip(throttle, 0.0, 1.0))
        brake = float(np.clip(brake, 0.0, 1.0))
        reverse = 0
        if self._launch_left and speed < 0.5:
            reverse = 1
            self._launch_left -= 1
            throttle, brake = 1.0, 0.0
        elif self._launch_left and speed >= 0.5:
            self._launch_left = 0
        info = dict(idx=idx, v_tgt=v_tgt, cte=self.cross_track_error(pos, idx), lookahead=L_la, reverse=reverse,
                    a_req=a_req, a_des=a_des, beta=beta_deg, a_meas=a_meas, a_residual=a_residual,
                    a_pre_limits=a_pre_limits, v_env=v_env)
        return throttle, steer, brake, info
