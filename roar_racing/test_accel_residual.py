"""Offline checks for residual bounds, controller parity and limiter ordering."""
import json
from pathlib import Path
import unittest

import numpy as np

from accel_residual import AccelResidual, BOUNDS, LIMIT, station_grid
from controller import ControllerParams, RacingController

ROOT = Path(__file__).resolve().parents[1]
COMP = ROOT / "ROAR_Competition" / "competition_code_fast"


class TestAccelResidual(unittest.TestCase):
    def setUp(self):
        with np.load(COMP / "racing_line.npz") as line:
            self.xy, self.v, self.kappa, self.center = (line[k] for k in ("line", "v", "kappa", "center"))
        self.cfg = dict.fromkeys(BOUNDS, 0.0)

    def test_local_support_and_bounds(self):
        cfg = {k: hi for k, (_, hi) in BOUNDS.items()}
        r = AccelResidual(self.center, cfg)
        s, _ = station_grid(self.center)
        self.assertEqual(r.correction(0, 100, 100), 0.0)
        idx = np.abs(s - 987.5).argmin()
        self.assertEqual(r.correction(idx, 100, 100), LIMIT)
        self.assertLess(r.correction(idx, 0, -8), r.correction(idx, 4, 8))
        with self.assertRaises(ValueError):
            AccelResidual(self.center, dict(cfg, speed_gain=float("nan")))

    def test_zero_residual_is_stock(self):
        from importlib.util import spec_from_file_location, module_from_spec
        spec = spec_from_file_location("stock_controller", COMP / "racing_controller.py")
        stock = module_from_spec(spec)
        spec.loader.exec_module(stock)
        params = json.loads((COMP / "controller_params.json").read_text())
        baseline = stock.RacingController(self.xy, self.v, self.kappa, stock.ControllerParams(**params))
        off = RacingController(self.xy, self.v, self.kappa, ControllerParams(**params))
        off.accel_residual = AccelResidual(self.center, self.cfg)
        for idx in list(range(0, len(self.xy), 2)) + [123, 124, 125]:
            speed = self.v[idx] + 1
            args = (self.xy[idx], baseline.heading[idx], speed)
            lhs = baseline.step(*args)
            rhs = off.step(*args)
            self.assertEqual(lhs[:3], rhs[:3])
            self.assertEqual(lhs[3], {k: rhs[3][k] for k in lhs[3]})

    def test_limits_still_apply(self):
        params = ControllerParams(ellipse_alat=1.0, lag_s=0.0, speed_preview_s=0.0)
        c = RacingController(self.xy, np.full(len(self.xy), 40.0), np.ones(len(self.xy)), params)
        c.accel_residual = AccelResidual(self.center, dict(self.cfg, chicane_bias=1.6))
        idx = np.abs(station_grid(self.center)[0] - 987.5).argmin()
        c.step(self.xy[idx], c.heading[idx], 15.0)
        info = c.step(self.xy[idx], c.heading[idx], 15.0)[3]
        self.assertEqual(info["a_residual"], LIMIT)
        self.assertGreater(info["a_pre_limits"], 0.0)
        self.assertEqual(info["a_des"], 0.0)
        c.p.kv = 0.01
        info = c.step(self.xy[idx], c.heading[idx], 45.0)[3]
        self.assertEqual(info["a_residual"], LIMIT)
        self.assertGreater(info["a_req"], 0.0)
        self.assertEqual(info["a_des"], -info["a_req"])


if __name__ == "__main__":
    unittest.main()
