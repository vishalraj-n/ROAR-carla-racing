"""Sanity test: controller drives a kinematic bicycle (with simple accel/brake limits) around the line."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from controller import RacingController, ControllerParams, STEER_SIGN
r = np.load(os.path.join(os.path.dirname(__file__), "racing_line.npz"))
p = ControllerParams()
c = RacingController(r["line"], r["v"], r["kappa"], p)
x, y = r["line"][0]; yaw = np.arctan2(*(r["line"][1]-r["line"][0])[::-1]); v = 0.0
dt, t, laps_s, max_cte, prev_idx, dist = 0.05, 0.0, 0.0, 0.0, 0, 0.0
while dist < r["ds"].sum() * 3 and t < 2000:
    th, st, br, info = c.step(np.array([x, y]), yaw, v, dt)
    delta = STEER_SIGN * st * p.max_steer_rad
    a = 8.0 * th - 12.0 * br
    v = max(v + a * dt, 0.0)
    yaw += v / p.wheelbase * np.tan(delta) * dt
    x += v * np.cos(yaw) * dt; y += v * np.sin(yaw) * dt
    dist += v * dt; t += dt
    if t > 5: max_cte = max(max_cte, abs(info["cte"]))
print(f"3 laps in {t:.1f}s sim (kinematic toy), max |cte| {max_cte:.2f} m")
