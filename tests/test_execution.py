import unittest
import numpy as np
from framework.firmware.cortex_m0_emulator import CortexM0Emulator
from framework.firmware.aes_execution_pipeline import AESExecutionPipeline

class TestCortexM0Emulator(unittest.TestCase):
    def test_assembler_and_single_instruction(self):
        emu = CortexM0Emulator()
        log = emu.run_assembly("movs r1, #42\nnop\n")
        self.assertGreaterEqual(len(log), 1)
        self.assertEqual(log[0]["mnemonic"], "movs")
        self.assertEqual(log[1]["registers"]["r1"], 42)

    def test_aes_pipeline_simulation(self):
        pipeline = AESExecutionPipeline()
        p = np.zeros(16, dtype=np.uint8)
        k = np.zeros(16, dtype=np.uint8)
        res = pipeline.run_trace_simulation(p, k)
        self.assertTrue(res["is_simulated"])
        self.assertEqual(res["total_instructions"], 113)
        self.assertEqual(res["total_cycles"], 209)
        self.assertEqual(len(res["simulated_trace_hw"]), 113)

if __name__ == "__main__":
    unittest.main()
