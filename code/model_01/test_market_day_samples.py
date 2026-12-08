import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from market_day_samples import delivery_timestamps, pad_delivery_values


class MarketDaySamplesTest(unittest.TestCase):
    def test_delivery_horizons_and_unique_utc_keys(self):
        for market in ("FR", "ES"):
            self.assertEqual(len(delivery_timestamps("2023-03-26", market)), 23)
            self.assertEqual(len(delivery_timestamps("2023-06-01", market)), 24)
            autumn = delivery_timestamps("2023-10-29", market)
            self.assertEqual(len(autumn), 25)
            self.assertTrue(autumn.is_unique)

    def test_padding_mask(self):
        padded, mask = pad_delivery_values(np.arange(23, dtype=float))
        self.assertEqual(padded.shape, (25,))
        self.assertEqual(int(mask.sum()), 23)
        self.assertTrue(np.array_equal(padded[:23], np.arange(23, dtype=float)))


if __name__ == "__main__":
    unittest.main()
