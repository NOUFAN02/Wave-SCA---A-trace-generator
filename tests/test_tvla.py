import unittest
import numpy as np
from framework.cpa.tvla import TVLAEngine

class TestTVLA(unittest.TestCase):
    def test_null_tvla(self):
        # Two random Gaussian groups should not leak (|t| < 4.5 with very high probability)
        rng = np.random.default_rng(123)
        g1 = rng.normal(0, 1, size=(100, 50))
        g2 = rng.normal(0, 1, size=(100, 50))
        t_vals, summary = TVLAEngine.compute_welch_ttest(g1, g2)
        self.assertEqual(len(t_vals), 50)
        self.assertLess(summary["max_abs_t"], 4.5)
        self.assertFalse(summary["is_leaking"])

    def test_leaking_tvla(self):
        # Inject deliberate leakage at sample 25
        rng = np.random.default_rng(456)
        g1 = rng.normal(0, 1, size=(100, 50))
        g2 = rng.normal(0, 1, size=(100, 50))
        g1[:, 25] += 2.0  # Large mean difference
        t_vals, summary = TVLAEngine.compute_welch_ttest(g1, g2)
        self.assertTrue(summary["is_leaking"])
        self.assertEqual(summary["max_leaking_sample"], 25)
        self.assertGreater(summary["max_abs_t"], 4.5)

if __name__ == "__main__":
    unittest.main()

