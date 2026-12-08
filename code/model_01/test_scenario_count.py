import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_common_probability_decision import make_scenarios


class ScenarioCountTest(unittest.TestCase):
    def test_multiple_registered_counts(self):
        q50 = np.linspace(20.0, 80.0, 24)
        q10 = q50 - 10.0
        q90 = q50 + 10.0
        corr = np.eye(24)
        rng = np.random.default_rng(20260918)
        for count in (365, 1024, 4096):
            scenarios = make_scenarios(
                q10, q50, q90, corr, rng.standard_normal((count, 24))
            )
            self.assertEqual(scenarios.shape, (count, 24))
            self.assertTrue(np.isfinite(scenarios).all())


if __name__ == "__main__":
    unittest.main()
