import unittest

import numpy as np

from run_dec01 import Battery, constraint_residual, optimize_dispatch, settlement


class TestDec01(unittest.TestCase):
    def setUp(self):
        self.battery = Battery()
        self.prices = np.array([20, 18, 17, 16, 18, 25, 40, 55, 60, 50, 42, 35, 30, 28, 27, 30, 45, 70, 75, 60, 45, 35, 28, 24], dtype=float)

    def test_constraints(self):
        schedule = optimize_dispatch(self.prices, self.battery)
        self.assertLessEqual(constraint_residual(schedule, self.battery), 1e-7)

    def test_oracle_weakly_dominates_feasible_wrong_forecast(self):
        oracle = optimize_dispatch(self.prices, self.battery)
        wrong = optimize_dispatch(self.prices[::-1], self.battery)
        oracle_profit = settlement(oracle, self.prices, self.battery)[0]
        wrong_profit = settlement(wrong, self.prices, self.battery)[0]
        self.assertGreaterEqual(oracle_profit + 1e-7, wrong_profit)

    def test_constant_price_allows_no_trade(self):
        schedule = optimize_dispatch(np.full(24, 50.0), self.battery)
        profit = settlement(schedule, np.full(24, 50.0), self.battery)[0]
        self.assertGreaterEqual(profit, -1e-7)


if __name__ == "__main__":
    unittest.main()
