import os
import tempfile
import unittest

import numpy as np

from framework.firmware.firmware_image import load_firmware, parse_intel_hex
from framework.paths import PROJECT_ROOT, firmware_elf_path
from framework.waveform.device_profile import DeviceProfile
from framework.waveform.trace_synthesizer import (
    DATA_FEATURES, FEATURES, INSTRUCTION_CLASSES, split_data_features,
)

ELF = firmware_elf_path("O2")
PROFILE = os.path.join(PROJECT_ROOT, "profiles", "cortex_m0_setup.npz")
KEY = bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")
PT = bytes.fromhex("6bc1bee22e409f96e93d7e117393172a")
CT = "3ad77bb40d7a3660a89ecaf32466ef97"


def to_intel_hex(segments):
    lines = []
    for seg in segments:
        upper = None
        for off in range(0, len(seg.data), 16):
            addr = seg.vaddr + off
            if addr >> 16 != upper:
                upper = addr >> 16
                rec = bytes([2, 0, 0, 4]) + upper.to_bytes(2, "big")
                lines.append(":" + (rec + bytes([(-sum(rec)) & 0xFF])).hex().upper())
            chunk = seg.data[off:off + 16]
            rec = bytes([len(chunk)]) + (addr & 0xFFFF).to_bytes(2, "big") + b"\x00" + chunk
            lines.append(":" + (rec + bytes([(-sum(rec)) & 0xFF])).hex().upper())
    lines.append(":00000001FF")
    return "\n".join(lines)


class TestDataFeatureSplit(unittest.TestCase):
    def test_split_puts_values_in_class_columns(self):
        base = np.array([[3, 5, 2, 1, 15], [4, 0, 0, 0, 0]], dtype=float)
        out = split_data_features(["load_flash", "alu"], base)
        self.assertEqual(out.shape, (2, len(DATA_FEATURES)))
        self.assertEqual(out[0, DATA_FEATURES.index("mem_data_hw@load_flash")], 5)
        self.assertEqual(out[0, DATA_FEATURES.index("reg_hd@load_flash")], 3)
        self.assertEqual(out[1, DATA_FEATURES.index("reg_hd@alu")], 4)
        self.assertEqual(np.count_nonzero(out[1]), 1)  # ALU has no memory features


@unittest.skipUnless(os.path.exists(ELF), "firmware not built (python scripts/build_firmware.py)")
class TestFirmwareRunner(unittest.TestCase):
    def test_generic_runner_elf(self):
        from framework.firmware.firmware_runner import FirmwareRunner
        r = FirmwareRunner(load_firmware(ELF))
        r.write("g_key", KEY); r.call("sca_set_key", record=False); r.snapshot()
        r.write("g_buf", PT); log = r.call("sca_encrypt")
        self.assertEqual(r.read("g_buf", 16).hex(), CT)
        self.assertGreater(len(log), 5000)
        self.assertEqual(len(r.peripheral_accesses), 0)
        r.restore(); r.write("g_buf", PT); r.call("sca_encrypt", record=False)
        self.assertEqual(r.read("g_buf", 16).hex(), CT)

    def test_intel_hex_matches_elf(self):
        from framework.firmware.firmware_runner import FirmwareRunner
        elf = load_firmware(ELF)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "fw.hex")
            with open(path, "w") as f:
                f.write(to_intel_hex(elf.segments))
            hx = load_firmware(path)
        self.assertEqual(sum(len(s.data) for s in hx.segments), sum(len(s.data) for s in elf.segments))
        sym = {n: hex(elf.symbols[n].address) for n in ("g_key", "g_buf", "sca_set_key", "sca_encrypt")}
        r = FirmwareRunner(hx)
        r.write(sym["g_key"], KEY); r.call(sym["sca_set_key"], record=False)
        r.write(sym["g_buf"], PT); r.call(sym["sca_encrypt"], record=False)
        self.assertEqual(r.read(sym["g_buf"], 16).hex(), CT)

    def test_parse_intel_hex_rejects_bad_checksum(self):
        with self.assertRaises(ValueError):
            parse_intel_hex(":0100000001FF\n")


@unittest.skipUnless(os.path.exists(ELF) and os.path.exists(PROFILE), "firmware or profile missing")
class TestTraceGenerator(unittest.TestCase):
    def test_full_trace_generation(self):
        from framework.firmware.firmware_runner import FirmwareRunner
        from framework.waveform.firmware_trace_generator import FirmwareTraceGenerator
        profile = DeviceProfile.load(PROFILE)
        self.assertEqual(profile.feature_kernels.shape[0], len(FEATURES))
        r = FirmwareRunner(load_firmware(ELF))
        r.write("g_key", KEY); r.call("sca_set_key", record=False); r.snapshot()
        rng = np.random.default_rng(0)

        def run(pt):
            r.restore(); r.write("g_buf", pt)
            return r.call("sca_encrypt")
        logs = [run(PT), run(PT)]
        ref = [run(rng.bytes(16)) for _ in range(8)]
        traces, info = FirmwareTraceGenerator(profile).synthesize(logs, ref + logs, noise=False)
        cycles = logs[0][-1]["cumulative_cycle"]
        self.assertEqual(traces.shape[0], 2)
        self.assertGreaterEqual(traces.shape[1], int(cycles * profile.samples_per_cycle))
        self.assertTrue(np.all(np.isfinite(traces)))
        np.testing.assert_allclose(traces[0], traces[1])          # same input, no noise -> identical
        self.assertEqual(info["timing_mode"], "constant")
        self.assertIn("multi_transfer", info["fallback_classes"])  # push/pop not in training data
        self.assertEqual(sum(info["class_counts_first_trace"][c] for c in INSTRUCTION_CLASSES), len(logs[0]))


if __name__ == "__main__":
    unittest.main()
