import unittest

import torch

from run_patchtst_quantile_rolling import HORIZON, LOOKBACK, PatchTSTFutureQuantile


class PatchTSTUnitsTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(20261023)
        self.model = PatchTSTFutureQuantile().eval()
        self.history = torch.randn(2, LOOKBACK)
        self.covariates = torch.randn(2, HORIZON, 7)

    def test_historical_level_shift_is_restored(self):
        with torch.no_grad():
            reference = self.model(self.history, self.covariates)
            shifted = self.model(self.history+5., self.covariates)
        torch.testing.assert_close(shifted-reference, torch.full_like(reference, 5.), atol=2e-5, rtol=1e-5)

    def test_input_units_convert_to_target_units(self):
        with torch.no_grad():
            reference = self.model(self.history, self.covariates)
            self.model.input_to_target_scale.fill_(2.)
            self.model.input_to_target_offset.fill_(7.)
            converted = self.model(self.history, self.covariates)
        torch.testing.assert_close(converted, 2.*reference+7.)
        self.assertTrue(torch.all(converted[..., 0] <= converted[..., 1]))
        self.assertTrue(torch.all(converted[..., 1] <= converted[..., 2]))


if __name__ == "__main__":
    unittest.main()
