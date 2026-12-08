import unittest
import numpy as np
from run_dec03 import Battery, optimize_cvar
class TestDec03(unittest.TestCase):
    def test_risk_neutral_returns_feasible_schedule(self):
        p=np.linspace(10,80,24); s=np.stack([p-5,p,p+5]); r=optimize_cvar(s,0.0,Battery()); self.assertEqual(len(r['charge_mw']),24); self.assertAlmostEqual(r['soc_mwh'][-1],0.0,places=8)
    def test_cvar_returns_finite_tail(self):
        p=np.linspace(10,80,24); s=np.stack([p-30,p,p+30]); r=optimize_cvar(s,.5,Battery()); self.assertTrue(np.isfinite(r['scenario_loss_cvar']))
if __name__=='__main__': unittest.main()
