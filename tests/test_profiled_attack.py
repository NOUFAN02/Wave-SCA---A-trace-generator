import importlib
import unittest

import numpy as np

from framework.models.aes import SBOX, HW_LUT

pa = importlib.import_module("scripts.profiled_attack")


class TestProfiledAttackCore(unittest.TestCase):
    """The template + guessing-entropy machinery on controlled Hamming-weight data."""

    def _dataset(self, n, k_true, alpha, sigma, rng, n_poi=4):
        pb = rng.integers(0, 256, n, dtype=np.uint8)
        hw = HW_LUT[SBOX[pb ^ k_true]].astype(float)
        # leakage proportional to HW at the POIs, plus noise
        X = alpha * hw[:, None] + rng.normal(0, sigma, (n, n_poi))
        return pb, X

    def test_true_key_ranks_first(self):
        rng = np.random.default_rng(0)
        k_true = 0xCA
        pb_p, Xp = self._dataset(4000, k_true, alpha=1.0, sigma=1.0, rng=rng)
        hw_p = HW_LUT[SBOX[pb_p ^ k_true]]
        mu, cinv = pa.templates(Xp, hw_p)
        self.assertEqual(mu.shape[0], 9)

        pb_a, Xa = self._dataset(500, k_true, alpha=1.0, sigma=1.0, rng=rng)
        Xa = Xa - Xa.mean(0)
        pa.N_ATTACK_GRID, pa.DRAWS = [100], 20
        ge = pa.guessing_entropy(mu, cinv, Xa, pb_a, k_true, np.random.default_rng(1))
        self.assertLess(ge[-1], 1.5)   # true key recovered to (near) rank 1

    def test_wrong_leakage_model_fails(self):
        """Templates with no HW dependence must not recover the key."""
        rng = np.random.default_rng(2)
        k_true = 0x3B
        pb_p, Xp = self._dataset(4000, k_true, alpha=0.0, sigma=1.0, rng=rng)  # no leakage
        hw_p = HW_LUT[SBOX[pb_p ^ k_true]]
        mu, cinv = pa.templates(Xp, hw_p)
        pb_a, Xa = self._dataset(500, k_true, alpha=0.0, sigma=1.0, rng=rng)
        Xa = Xa - Xa.mean(0)
        pa.N_ATTACK_GRID, pa.DRAWS = [100], 20
        ge = pa.guessing_entropy(mu, cinv, Xa, pb_a, k_true, np.random.default_rng(3))
        self.assertGreater(ge[-1], 20)  # no information -> rank near random (128)


if __name__ == "__main__":
    unittest.main()
