import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "dec_01"))
sys.path.insert(0, str(ROOT / "code" / "dec_03"))
from run_dec01 import Battery, constraint_residual, optimize_dispatch
from run_dec03 import optimize_cvar


class VariableHorizonDispatchTest(unittest.TestCase):
    def test_point_and_cvar_accept_dst_horizons(self):
        battery = Battery()
        rng = np.random.default_rng(20260918)
        for hours in (23, 24, 25):
            prices = 50 + 20 * np.sin(np.linspace(0, 2 * np.pi, hours, endpoint=False))
            point = optimize_dispatch(prices, battery)
            self.assertEqual(len(point["soc_mwh"]), hours)
            self.assertLess(constraint_residual(point, battery), 1e-8)

            scenarios = prices + rng.normal(0, 4, size=(64, hours))
            policy = optimize_cvar(scenarios, 0.5, battery)
            self.assertEqual(len(policy["soc_mwh"]), hours)
            self.assertLess(constraint_residual(policy, battery), 1e-8)


if __name__ == "__main__":
    unittest.main()
