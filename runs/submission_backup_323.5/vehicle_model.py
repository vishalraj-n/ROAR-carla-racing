"""Identified longitudinal model of CARLA vehicle.tesla.model3 on Monza (0.05 s control step).

Measured with roar_racing/brake_map.py (runs/throttle_map.json, runs/brake_map.json):
  * accel(v, throttle) with brake=0 — note throttle=0 is a strong brake (engine/drivetrain
    damping): -5.3 m/s^2 @20 m/s, -11.3 @60.
  * brake adds roughly linearly on top of coasting: extra(v) * brake.
  * engine rev limit -> top speed ~72.6 m/s.
  * ~0.15 s actuator lag.
"""
import numpy as np

V_GRID = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0])
TH_GRID = np.linspace(0.0, 1.0, 11)
# ACC_TABLE[i_v, i_th]
ACC_TABLE = np.array([
    [-2.89, -2.35, -1.737, -1.108, -0.461, 0.212, 0.912, 1.664, 2.44, 3.229, 4.073],
    [-5.289, -4.578, -3.838, -3.032, -2.222, -1.343, -0.421, 0.547, 1.554, 2.613, 3.712],
    [-7.233, -6.444, -5.589, -4.708, -3.751, -2.716, -1.643, -0.486, 0.739, 2.011, 3.333],
    [-8.845, -7.986, -7.077, -6.104, -5.064, -3.934, -2.729, -1.438, -0.042, 1.424, 2.936],
    [-10.148, -9.282, -8.328, -7.311, -6.2, -5.002, -3.711, -2.306, -0.781, 0.849, 2.526],
    [-11.258, -10.37, -9.414, -8.362, -7.215, -5.968, -4.602, -3.111, -1.493, 0.269, 2.096],
    [-12.332, -11.452, -10.501, -9.447, -8.28, -7.001, -5.603, -4.068, -2.372, -0.526, 0.779],
])
V_TOP = 72.5
# extra decel per unit brake on top of coasting, measured at 20/40/60 m/s
BRAKE_V = np.array([0.0, 20.0, 40.0, 60.0, 80.0])
BRAKE_EXTRA = np.array([6.5, 5.9, 4.8, 3.8, 3.0])
ACTUATOR_LAG_S = 0.15


def _row(v):
    """Interpolated acceleration row over TH_GRID at speed v."""
    v = float(np.clip(v, V_GRID[0], V_GRID[-1]))
    k = int(np.clip(np.searchsorted(V_GRID, v) - 1, 0, len(V_GRID) - 2))
    w = (v - V_GRID[k]) / (V_GRID[k + 1] - V_GRID[k])
    return (1 - w) * ACC_TABLE[k] + w * ACC_TABLE[k + 1]


def accel_full_throttle(v):
    v = np.asarray(v, dtype=float)
    a = np.interp(v, np.concatenate([[0.0], V_GRID, [V_TOP]]),
                  np.concatenate([[4.3], ACC_TABLE[:, -1], [0.0]]))
    return np.where(v >= V_TOP, 0.0, a)


def coast_decel(v):
    """Positive decel at throttle=0, brake=0."""
    v = np.asarray(v, dtype=float)
    return np.interp(v, np.concatenate([[0.0], V_GRID]), np.concatenate([[0.0], -ACC_TABLE[:, 0]]))


def max_decel(v):
    """Positive decel at full brake (short-window measurement; sustained braking is ~10% stronger)."""
    return coast_decel(v) + np.interp(v, BRAKE_V, BRAKE_EXTRA)


def inverse(v, a_des):
    """Map desired longitudinal acceleration to (throttle, brake)."""
    row = _row(v)
    if a_des >= row[-1]:
        return 1.0, 0.0
    if a_des >= row[0]:
        return float(np.interp(a_des, row, TH_GRID)), 0.0
    extra = float(np.interp(v, BRAKE_V, BRAKE_EXTRA))
    return 0.0, float(np.clip((row[0] - a_des) / extra, 0.0, 1.0))


# cornering scrub drag (extra decel vs straight-line table) as a function of |lateral accel|,
# fitted from full-throttle cornering logs (runs/sweeps/lqr_*.npz)
SCRUB_ALAT = np.array([0.0, 2.5, 7.5, 12.5, 17.5, 22.5, 27.5, 32.5, 37.5, 45.0])
SCRUB_DEC = np.array([0.0, 0.17, 0.74, 1.86, 2.68, 3.48, 4.79, 6.01, 8.13, 11.5])


def scrub_decel(a_lat):
    return np.interp(np.abs(a_lat), SCRUB_ALAT, SCRUB_DEC, right=SCRUB_DEC[-1] + 0.4 * (np.abs(a_lat) - 45.0))
