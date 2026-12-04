import unittest
import numpy as np
from framework.models.aes import SBOX, HW_LUT, hamming_weight, hamming_distance
from framework.models.leakage_models import SBoxOutputHW, AddRoundKeyHW, RegisterOverwriteHD
from framework.cpa.cpa_engine import CPAEngine

class TestCPAModule(unittest.TestCase):
    def test_sbox_lut(self):
        self.assertEqual(len(SBOX), 256)
        self.assertEqual(SBOX[0], 0x63)
        self.assertEqual(SBOX[0xFF], 0x16)

    def test_hw_lut(self):
        self.assertEqual(HW_LUT[0], 0)
        self.assertEqual(HW_LUT[1], 1)
        self.assertEqual(HW_LUT[0xFF], 8)
        self.assertEqual(HW_LUT[0x0F], 4)

    def test_hypotheses_shape(self):
        P = np.zeros((10, 16), dtype=np.uint8)
        hw = SBoxOutputHW()
        H = hw.generate_hypotheses(P, 0)
        self.assertEqual(H.shape, (10, 256))

    def test_cpa_synthetic_ground_truth(self):
        """Verify CPA mathematically recovers known key from synthetic linear leakage."""
        rng = np.random.default_rng(12345)
        N = 500
        known_key = 0x5A
        P = rng.integers(0, 256, size=(N, 16), dtype=np.uint8)
        
        # Synthetic power: leakage = 3.0 * HW(SBox(P[0] ^ 0x5A)) + noise
        leakage = 3.0 * HW_LUT[SBOX[P[:, 0] ^ known_key]]
        noise = rng.normal(0, 2.0, size=(N, 10))
        synthetic_traces = noise
        synthetic_traces[:, 5] += leakage # inject at sample 5
        
        # Mock traces path or engine array
        cpa = CPAEngine.__new__(CPAEngine)
        cpa.traces_path = "mock"
        cpa._traces_mmap = synthetic_traces
        
        res = cpa.run_cpa(
            plaintexts=P,
            byte_idx=0,
            leakage_model=SBoxOutputHW(),
            sample_range=(0, 10),
            sample_step=1
        )
        self.assertEqual(res["best_guess"], known_key)
        self.assertEqual(res["best_sample"], 5)
        self.assertGreater(res["best_corr"], 0.7)

if __name__ == "__main__":
    unittest.main()

