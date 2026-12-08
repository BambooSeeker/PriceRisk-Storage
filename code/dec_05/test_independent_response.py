import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from evaluate_independent_response import prices, fit_model, intervals, expected_delivery_timestamps


class IndependentResponseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = pd.DataFrame({'demand':np.linspace(0,10000,1000),'context':np.tile([0.,1.],500)})
        with threadpool_limits(limits=2):
            cls.model = fit_model(cls.x, .01*cls.x.demand+4*cls.x.context, 15)

    def test_zero_injection_preserves_actual_price(self):
        actual = np.linspace(-80,200,len(self.x))
        result, delta = prices(self.model,self.x,actual,np.zeros(len(self.x)))
        np.testing.assert_array_equal(result,actual)
        np.testing.assert_array_equal(delta,0.)

    def test_injection_response_has_economic_sign(self):
        for net in [-1000, 1000]:
            _, delta = prices(self.model,self.x,np.zeros(len(self.x)),np.full(len(self.x),net))
            self.assertTrue(np.all(delta*net<=1e-9))

    def test_context_remains_fixed(self):
        before = self.x.copy()
        prices(self.model,self.x,np.zeros(len(self.x)),np.ones(len(self.x))*500)
        pd.testing.assert_frame_equal(before,self.x)

    def test_paired_constant_gain_interval(self):
        b = np.arange(100,dtype=float)
        np.testing.assert_allclose(intervals(b+7,b),[7,7])

    def test_local_delivery_days_include_dst(self):
        for market in ['FR','ES']:
            self.assertEqual(len(expected_delivery_timestamps(pd.Timestamp('2023-03-26'),market)),23)
            self.assertEqual(len(expected_delivery_timestamps(pd.Timestamp('2023-10-29'),market)),25)
            self.assertEqual(len(expected_delivery_timestamps(pd.Timestamp('2023-01-01'),market)),24)


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        unittest.main()
