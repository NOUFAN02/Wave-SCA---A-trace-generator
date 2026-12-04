import unittest
import numpy as np
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from framework.calibration.calibration_utils import (
    split_indices, build_rlc_kernel, build_feature_matrix,
    synthesize_waveform_from_weights, RECOVERED_KEY, FEATURE_NAMES
)
from framework.firmware.aes_execution_pipeline import AESExecutionPipeline

class TestCalibration(unittest.TestCase):
    def test_split_indices_partitioning(self):
        """Verify train/test split is disjoint, correctly sized, and deterministic."""
        train_a, test_a = split_indices(1000, train_frac=0.6, seed=42)
        train_b, test_b = split_indices(1000, train_frac=0.6, seed=42)
        
        self.assertEqual(len(train_a), 600)
        self.assertEqual(len(test_a), 400)
        np.testing.assert_array_equal(train_a, train_b)
        np.testing.assert_array_equal(test_a, test_b)
        
        # Test disjointness
        intersection = np.intersect1d(train_a, test_a)
        self.assertEqual(len(intersection), 0)
        
        # Test full coverage
        union = np.union1d(train_a, test_a)
        self.assertEqual(len(union), 1000)

    def test_rlc_kernel_bipolar_properties(self):
        """Verify RLC kernel generates a damped bipolar oscillatory response."""
        tau = 30.0
        period = 40.0
        kernel = build_rlc_kernel(tau=tau, period=period, scale=1.0, kernel_len=120)
        
        self.assertEqual(len(kernel), 120)
        self.assertTrue(np.any(kernel > 0), "Kernel must exhibit positive phase")
        self.assertTrue(np.any(kernel < 0), "Kernel must exhibit negative rebound phase")
        self.assertAlmostEqual(np.max(np.abs(kernel)), 1.0, places=5)
        # Check damping: end amplitude must be smaller than peak
        self.assertLess(abs(kernel[-1]), 0.1)

    def test_feature_matrix_dimensions_and_semantics(self):
        """Verify the full-rank feature matrix (one column per FEATURE_NAMES entry) has valid values."""
        pipeline = AESExecutionPipeline()
        dummy_pt = np.zeros(16, dtype=np.uint8)
        sim_res = pipeline.run_trace_simulation(dummy_pt, RECOVERED_KEY)
        log = sim_res["execution_log"]

        F = build_feature_matrix(log)
        self.assertEqual(F.shape, (len(log), len(FEATURE_NAMES)))

        # Column 0: baseline must be identically 1.0
        np.testing.assert_array_equal(F[:, 0], np.ones(len(log)))

        # Microarchitectural transition columns must be non-negative
        col = {name: i for i, name in enumerate(FEATURE_NAMES)}
        self.assertTrue(np.all(F[:, col["reg_hd"]] >= 0), "Register HD must be non-negative")
        self.assertTrue(np.all(F[:, col["mem_data_hw"]] >= 0), "Memory Data HW must be non-negative")
        self.assertTrue(np.all(F[:, col["mem_data_hd"]] >= 0), "Memory Data HD must be non-negative")

    def test_waveform_synthesis_shape_and_finiteness(self):
        """Verify waveform synthesis produces valid 15,000-sample finite array."""
        pipeline = AESExecutionPipeline()
        dummy_pt = np.zeros(16, dtype=np.uint8)
        sim_res = pipeline.run_trace_simulation(dummy_pt, RECOVERED_KEY)
        log = sim_res["execution_log"]
        
        weights = np.ones(len(FEATURE_NAMES), dtype=np.float64)
        wf = synthesize_waveform_from_weights(
            execution_log=log,
            weights=weights,
            tau=30.0,
            period=40.0,
            scale=0.01,
            start_offset=2100,
            samples_per_cycle=31.0,
            total_samples=15000
        )
        self.assertEqual(len(wf), 15000)
        self.assertFalse(np.any(np.isnan(wf)), "Waveform must not contain NaN")
        self.assertFalse(np.any(np.isinf(wf)), "Waveform must not contain Inf")
        self.assertTrue(np.max(np.abs(wf)) > 0, "Waveform must have non-zero energy")

if __name__ == "__main__":
    unittest.main()

