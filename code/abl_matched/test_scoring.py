import unittest
import numpy as np
import pandas as pd
from scoring import hourly_scores, block_indices, paired_profit, forecast_contrasts


class ScoringTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame(dict(date=['2023-01-01']*3, hour=[0,1,2],
                                 actual=[-2,0,2], q10=[-1]*3, q50=[0]*3, q90=[1]*3))

    def test_interval_penalty(self):
        np.testing.assert_array_equal(hourly_scores(self.frame()).interval_score80.to_numpy(), [12,2,12])

    def test_pinball(self):
        np.testing.assert_allclose(hourly_scores(self.frame()).pinball, [11/15,1/15,11/15])

    def test_crossing_rejected(self):
        f=self.frame(); f['q10']=2
        with self.assertRaises(ValueError): hourly_scores(f)

    def test_nonfinite_rejected(self):
        f=self.frame(); f.loc[0,'actual']=np.nan
        with self.assertRaises(ValueError): hourly_scores(f)

    def test_paired_identity(self):
        r=paired_profit(np.arange(20),np.arange(20))
        for k in ['mean_change','mean_ci_low','mean_ci_high','p5_change','p5_ci_low','p5_ci_high']:
            self.assertEqual(r[k],0)

    def test_paired_translation(self):
        r=paired_profit(np.arange(20),np.arange(20)+3)
        for k in ['mean_change','mean_ci_low','mean_ci_high','p5_change','p5_ci_low','p5_ci_high']:
            self.assertAlmostEqual(r[k],3)

    def test_forecast_identity(self):
        for r in forecast_contrasts(self.frame(),self.frame()):
            self.assertEqual(r['change'],0)

    def test_blocks(self):
        idx=block_indices(31)
        self.assertEqual(idx.shape,(2000,31))
        np.testing.assert_equal(idx,block_indices(31))
        np.testing.assert_equal(np.diff(idx[:,:7],axis=1)%31,1)


if __name__=='__main__': unittest.main()
