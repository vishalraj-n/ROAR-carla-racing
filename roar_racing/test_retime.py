import os
import tempfile
import unittest

import numpy as np

import racing_line as rl
from retime import retime, speed_offset_array


class SpeedOffsetTests(unittest.TestCase):
    def test_offset_wraps_and_tapers(self):
        center = np.array([[0, 0], [1, 0], [2, 0], [2, 1], [1, 1], [0, 1]])
        dv = speed_offset_array(center, [[0, 2, -2]])
        np.testing.assert_allclose(dv, [-2, -1, 0, 0, 0, -1])

    def test_offset_reaches_both_passes(self):
        kappa = np.zeros(100)
        ds = np.ones(100)
        vp = rl.VehicleParams(v_max=20)
        offsets = np.zeros(100)
        offsets[50] = -5
        v = rl.speed_profile(kappa, ds, vp, cap_offsets=offsets)
        self.assertEqual(v[50], 15)
        self.assertLess(v[49], 20)  # brakes before the offset
        self.assertLess(v[51], 20)  # accelerates out of the offset

    def test_zero_offsets_preserve_profile_and_geometry(self):
        theta = np.arange(100) * (2 * np.pi / 100)
        center = 50 * np.stack([np.cos(theta), np.sin(theta)], axis=1)
        with tempfile.TemporaryDirectory() as tmp:
            src, baseline, modified = (os.path.join(tmp, name + '.npz') for name in ('in', 'base', 'mod'))
            np.savez(src, center=center, line=center * 1.01)
            retime(src, baseline, {})
            retime(src, modified, {'speed_offsets': [[12, 10, 0]]})
            with np.load(baseline) as a, np.load(modified) as b:
                np.testing.assert_array_equal(a['v'], b['v'])
                np.testing.assert_array_equal(a['line'], b['line'])


if __name__ == '__main__':
    unittest.main()
