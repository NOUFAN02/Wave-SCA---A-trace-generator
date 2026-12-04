import os
import unittest

import numpy as np

from framework.firmware.cortex_m0_emulator import cortex_m0_cycles
from framework.paths import firmware_elf_path

ELF_AVAILABLE = os.path.exists(firmware_elf_path("O2"))


class TestCortexM0Timing(unittest.TestCase):
    def test_cycle_model(self):
        self.assertEqual(cortex_m0_cycles("ldrb", "r1, [r0, r1]", 3, False), 2)
        self.assertEqual(cortex_m0_cycles("adds", "r2, #4", 1, False), 1)
        self.assertEqual(cortex_m0_cycles("bne.n", "#0xdc", 0, True), 3)    # taken
        self.assertEqual(cortex_m0_cycles("bne.n", "#0xdc", 0, False), 1)   # not taken
        self.assertEqual(cortex_m0_cycles("push", "{r4, r5, r6, r7, lr}", 5, False), 6)
        self.assertEqual(cortex_m0_cycles("pop", "{r4, r5, r6, r7, pc}", 5, True), 9)
        self.assertEqual(cortex_m0_cycles("bl", "#0x100", 0, True), 4)


@unittest.skipUnless(ELF_AVAILABLE, "firmware not built (python scripts/build_firmware.py)")
class TestFirmwareAESPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from framework.firmware.firmware_aes_pipeline import FirmwareAESPipeline
        key = np.frombuffer(bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c"), dtype=np.uint8)
        cls.pipe = FirmwareAESPipeline(key)
        pt = np.frombuffer(bytes.fromhex("6bc1bee22e409f96e93d7e117393172a"), dtype=np.uint8)
        cls.res = cls.pipe.run_trace_simulation(pt)

    def test_real_firmware_produces_fips197_ciphertext(self):
        self.assertEqual(bytes(self.res["ciphertext"]).hex(), "3ad77bb40d7a3660a89ecaf32466ef97")

    def test_full_encryption_length(self):
        self.assertGreater(self.res["total_cycles"], 7000)
        self.assertGreater(self.res["total_instructions"], 5000)

    def test_round1_sbox_order_and_spacing(self):
        lookups = self.pipe.round1_sbox_lookups(self.res["execution_log"])
        self.assertEqual([l["byte"] for l in lookups],
                         [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15])  # column-major
        gaps = np.diff([l["start_cycle"] for l in lookups])
        self.assertEqual(list(gaps), [11, 11, 11, 17] * 3 + [11, 11, 11])

    def test_first_sbox_lookup_anchored_to_measured_peak(self):
        first = self.pipe.round1_sbox_lookups(self.res["execution_log"])[0]
        sample = self.res["execution_log"][first["event_index"]]["sample"]
        self.assertAlmostEqual(sample, 2286.0, places=6)


if __name__ == "__main__":
    unittest.main()
