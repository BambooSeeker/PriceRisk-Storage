import unittest

import numpy as np

from joint_optimizer import cvar_loss, objective, profits, solve_quadratic


class JointRiskTests(unittest.TestCase):
    def test_translation_equivariance_includes_cost_and_impact(self):
        samples = np.array([[10., 100.], [30., 60.], [20., 80.]])
        schedule = dict(charge_mw=np.array([1., 0.]), discharge_mw=np.array([0., .9025]))
        net = schedule["discharge_mw"]-schedule["charge_mw"]
        delta = -2.*net
        deterministic = delta@net-5*np.sum(schedule["charge_mw"]+schedule["discharge_mw"])
        expected = samples.mean(0)@net + 1.5*deterministic-.5*cvar_loss(-samples@net)
        self.assertAlmostEqual(objective(schedule, samples, delta, .5), expected)

    def test_exact_mode_excludes_negative_price_simultaneous_cycling(self):
        samples = np.tile([-300., -300., 40., 100.], (20, 1))
        result = solve_quadratic(samples, np.zeros(4), np.full(4, -.5), .5)
        self.assertLess(np.max(result["charge_mw"]*result["discharge_mw"]), 1e-6)
        self.assertLess(result["physical_residual"], 2e-5)

    def test_zero_response_reduces_to_same_risk_objective(self):
        samples = np.array([[5., 70., 20.], [15., 90., 40.], [2., 45., 15.]])
        result = solve_quadratic(samples, np.zeros(3), np.zeros(3), .5)
        values = profits(result, samples, np.zeros(3))
        self.assertAlmostEqual(result["objective_eur"], values.mean()-.5*cvar_loss(-values), places=4)


if __name__ == "__main__":
    unittest.main()
