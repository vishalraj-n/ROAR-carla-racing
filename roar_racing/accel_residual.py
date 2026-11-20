"""Bounded, local longitudinal correction; station is measured along the centerline."""
import numpy as np


# Picked from the unperturbed baseline, not the held-out runs.
WINDOWS = ((987.5, 30.0), (5502.0, 45.0))
BOUNDS = {"chicane_bias": (-0.8, 1.6), "hairpin_bias": (-0.8, 1.6),
          "speed_gain": (-0.4, 0.8), "accel_gain": (-0.6, 0.6)}
LIMIT = 1.5  # m/s² before the controller's existing limits


def station_grid(center):
    seg = np.linalg.norm(np.roll(center, -1, axis=0) - center, axis=1)
    return np.r_[0.0, np.cumsum(seg[:-1])], float(seg.sum())


class AccelResidual:
    def __init__(self, center, cfg):
        if set(cfg) != set(BOUNDS) or any(not lo <= cfg[k] <= hi for k, (lo, hi) in BOUNDS.items()):
            raise ValueError(f"acceleration residual coefficients must be in {BOUNDS}")
        self.bias = np.array([cfg["chicane_bias"], cfg["hairpin_bias"]])
        self.speed_gain = cfg["speed_gain"]
        self.accel_gain = cfg["accel_gain"]
        s, length = station_grid(center)
        middle, radius = np.array(WINDOWS).T
        dist = np.abs((s[:, None] - middle + length / 2) % length - length / 2)
        self.weights = 0.5 * (1 + np.cos(np.pi * np.minimum(dist / radius, 1)))

    def correction(self, idx, speed_error, recent_accel):
        w = self.weights[idx]
        if not w.any():
            return 0.0
        state = (self.speed_gain * np.clip(speed_error / 4.0, -1, 1)
                 + self.accel_gain * np.clip(recent_accel / 8.0, -1, 1))
        return float(np.clip(w @ self.bias + w.sum() * state, -LIMIT, LIMIT))
