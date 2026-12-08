import unittest

import numpy as np
from scipy.spatial.distance import cdist

from dependence import (calendar_bootstrap_indices, crps, delivery_correlation,
                        energy_score, expected_shortfall_loss, marginal_samples,
                        rearrange, residual_correlation)


class DependenceTests(unittest.TestCase):
    def test_rearrangement_preserves_every_marginal_and_mean(self):
        rng = np.random.default_rng(73)
        margins = marginal_samples(np.array([[10, 20, 40], [-30, 0, 5]]))
        corr = np.array([[1., .8], [.8, 1.]])
        scenarios = rearrange(margins, corr, rng.normal(size=margins.shape))
        np.testing.assert_array_equal(np.sort(scenarios, axis=0), margins)
        np.testing.assert_allclose(scenarios.mean(0), margins.mean(0), atol=1e-12)

    def test_scores_match_pairwise_definitions(self):
        x = np.array([[0., 1.], [2., 3.], [-1., 2.]])
        y = np.array([1., 2.])
        expected = (np.linalg.norm(x-y, axis=1).mean() - .5*cdist(x, x).mean()) / np.sqrt(2)
        self.assertAlmostEqual(energy_score(x, y), expected)
        expected_crps = np.abs(x[:, 0]-1).mean() - .5*np.abs(x[:, None, 0]-x[None, :, 0]).mean()
        self.assertAlmostEqual(crps(x[:, 0], 1.), expected_crps)

    def test_expected_shortfall_uses_fractional_tail_mass(self):
        self.assertAlmostEqual(expected_shortfall_loss(np.arange(10), .85), (9+.5*8)/1.5)

    def test_repeated_dst_hour_is_positive_definite(self):
        rng = np.random.default_rng(10)
        corr = residual_correlation(rng.normal(size=(30, 24)))
        hours = [0, 1, 2, 2] + list(range(3, 24))
        result = delivery_correlation(corr, hours)
        self.assertEqual(result.shape, (25, 25))
        self.assertGreater(np.linalg.eigvalsh(result).min(), 0)

    def test_bootstrap_keeps_missing_calendar_date(self):
        positions, indices = calendar_bootstrap_indices(["2023-01-01", "2023-01-03"], 10)
        np.testing.assert_array_equal(positions, [0, 2])
        self.assertEqual(indices.shape, (10, 3))


if __name__ == "__main__":
    unittest.main()
