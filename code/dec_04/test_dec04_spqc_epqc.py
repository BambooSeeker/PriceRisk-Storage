import unittest

import numpy as np
import pandas as pd

from run_dec04_spqc_epqc import Battery, EPQCCurve, constraint_residual, solve_local_qp, expected_delivery_timestamps, add_delivery_coordinates


class SPQCEPQCtests(unittest.TestCase):
    def test_new_year_retains_local_midnight(self):
        for market in ("FR", "ES"):
            stamps = expected_delivery_timestamps(pd.Timestamp("2023-01-01"), market)
            self.assertEqual(len(stamps), 24)
            self.assertEqual(stamps[0], pd.Timestamp("2022-12-31T23:00:00Z"))
            frame = add_delivery_coordinates(pd.DataFrame({"timestamp_utc": stamps}), market)
            self.assertTrue(frame.delivery_date.eq("2023-01-01").all())
            self.assertFalse(stamps[1:].equals(stamps))

    def test_dst_days_have_exact_market_timestamps(self):
        for market in ("FR", "ES"):
            spring = expected_delivery_timestamps(pd.Timestamp("2023-03-26"), market)
            autumn = expected_delivery_timestamps(pd.Timestamp("2023-10-29"), market)
            self.assertEqual(len(spring), 23)
            self.assertEqual(len(autumn), 25)
            self.assertEqual(sum(autumn.tz_convert("Europe/Paris").hour == 2), 2)

    def test_epqc_is_monotone_in_demand(self):
        demand = np.linspace(1000, 2000, 200)
        price = 20 + 0.03 * demand + 2 * np.sin(demand / 20)
        curve = EPQCCurve(demand, price)
        values = curve.predict(np.linspace(1000, 2000, 500))
        self.assertTrue((np.diff(values) >= -1e-10).all())
        self.assertGreater(values[-1] - values[0], 20.0)

    def test_epqc_retains_local_price_response(self):
        rng = np.random.default_rng(20260918)
        demand = np.linspace(20000, 50000, 300)
        price = 15.0 + 0.004 * demand + rng.normal(0.0, 3.0, len(demand))
        curve = EPQCCurve(demand, price)
        centre = 35000.0
        decline = curve.predict(np.array([centre - 120.0]))[0] - curve.predict(
            np.array([centre])
        )[0]
        self.assertLess(decline, -0.1)

    def test_local_qp_is_physically_feasible(self):
        battery = Battery()
        horizon = 24
        x0 = np.zeros(horizon)
        prices = np.r_[np.full(8, 20.0), np.full(8, 80.0), np.full(8, 30.0)]
        schedule = solve_local_qp(x0, prices, np.full(horizon, -0.002), 30.0, battery)
        self.assertLess(constraint_residual(schedule, battery), 1e-5)
        self.assertLessEqual(np.max(np.abs(schedule["net_offer_mw"] - x0)), 30.0 + 1e-5)


if __name__ == "__main__":
    unittest.main()
