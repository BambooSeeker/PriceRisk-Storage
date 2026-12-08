import unittest
import numpy as np
from endpoint_calibration import order_statistic, fit_corrections, apply_corrections


class CalibrationTests(unittest.TestCase):
    def test_finite_sample_rank(self):
        self.assertEqual(order_statistic(np.arange(10), .8), 8)

    def test_insufficient_sample(self):
        with self.assertRaises(ValueError):
            order_statistic([1,2], .9)

    def test_directional_lower_error(self):
        y=np.r_[np.full(30,-5.), np.zeros(70)]
        c=fit_corrections(y,np.full(100,-1.),np.full(100,1.))
        self.assertEqual(c['directional'], (4.,0.))
        self.assertEqual(c['symmetric'], (4.,4.))

    def test_median_and_order_preserved(self):
        lo,mid,hi=apply_corrections([-1],[0],[1],(4.,0.))
        np.testing.assert_array_equal(mid,[0])
        self.assertLessEqual(lo[0],mid[0]);self.assertLessEqual(mid[0],hi[0])

    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):
            fit_corrections([np.nan],[-1],[1])

    def test_crossed_rejected(self):
        with self.assertRaises(ValueError):
            apply_corrections([2],[0],[1],(0,0))


if __name__ == '__main__':
    unittest.main()
