"""
Real-firmware AES simulation: runs the compiled tiny-AES-c image (Cortex-M0, -O2) in
the cycle-accurate emulator and maps executed cycles onto oscilloscope sample indices.

Timing model (fixed from the measured data, not fitted by the optimiser):
  - SAMPLES_PER_CYCLE = 21.25: least-squares fit of the 16 measured round-1 S-box CPA
    peaks against the emulated cycles (scripts/validate_firmware_timing.py). The SubBytes
    inner loop is 11 cycles/byte (measured spacing 234 samples) and the column change is
    17 cycles (measured 360 samples). With 21.25 every byte lands within ~1.3 samples;
    21.2 drifts to ~10 samples by the last byte.
  - The start offset is anchored so that the first round-1 S-box lookup (state byte 0)
    lands on the measured byte-0 S-box CPA peak, sample FIRST_SBOX_SAMPLE = 2286.

IMPORTANT: leakage values in the execution log are architectural estimates from
emulation, not physical power measurements.
"""
import os
from typing import Any, Dict, List, Optional

import numpy as np
import unicorn
from unicorn.arm_const import UC_ARM_REG_SP, UC_ARM_REG_LR

from framework.firmware.cortex_m0_emulator import CortexM0Emulator
from framework.firmware.elf_loader import load_elf
from framework.paths import firmware_elf_path

SAMPLES_PER_CYCLE = 21.25
FIRST_SBOX_SAMPLE = 2286

# Measured round-1 SubBytes CPA peaks (HW(SBox(P^K)), all 10,000 traces;
# reproduced by scripts/test_all_bytes.py). Index = AES state byte.
MEASURED_SBOX_PEAKS = [
    2286, 3348, 4410, 5474,
    2520, 3582, 4644, 5706,
    2754, 3816, 4878, 5942,
    2988, 4050, 5112, 6176,
]

FLASH_BASE, FLASH_SIZE = 0x00000000, 0x10000
RAM_BASE, RAM_SIZE = 0x20000000, 0x4000
STACK_TOP = RAM_BASE + RAM_SIZE


class FirmwareAESPipeline:
    """Execute the real compiled tiny-AES-c encryption for given plaintexts."""

    def __init__(self, key: np.ndarray, opt: str = "O2", elf_path: Optional[str] = None,
                 samples_per_cycle: float = SAMPLES_PER_CYCLE,
                 first_sbox_sample: int = FIRST_SBOX_SAMPLE):
        self.elf_path = elf_path or firmware_elf_path(opt)
        if not os.path.exists(self.elf_path):
            raise FileNotFoundError(
                f"{self.elf_path} not found - build it with: python scripts/build_firmware.py --opt {opt}")
        self.samples_per_cycle = float(samples_per_cycle)
        self.first_sbox_sample = int(first_sbox_sample)
        self.emulator = CortexM0Emulator()

        segments, self.symbols = load_elf(self.elf_path)
        for name in ("sca_set_key", "sca_encrypt", "sca_halt", "g_key", "g_buf", "sbox"):
            if name not in self.symbols:
                raise ValueError(f"{self.elf_path}: symbol '{name}' missing")
        self.sbox_addr = self.symbols["sbox"].address
        self.buf_addr = self.symbols["g_buf"].address

        self.uc = unicorn.Uc(unicorn.UC_ARCH_ARM, unicorn.UC_MODE_THUMB | unicorn.UC_MODE_MCLASS)
        self.uc.mem_map(FLASH_BASE, FLASH_SIZE)
        self.uc.mem_map(RAM_BASE, RAM_SIZE)
        for seg in segments:
            self.uc.mem_write(seg.vaddr, seg.data + b"\x00" * (seg.memsz - len(seg.data)))

        self.set_key(key)

    # ------------------------------------------------------------------ execution
    def _call(self, func: str, record: bool, max_instructions: int = 0) -> List[Dict[str, Any]]:
        halt = self.symbols["sca_halt"].address
        regs = {"sp": STACK_TOP, "lr": halt | 1}
        return self.emulator.execute(self.uc, self.symbols[func].address, halt, regs, record=record,
                                     max_instructions=max_instructions)

    def set_key(self, key: np.ndarray) -> None:
        """Run the firmware key expansion once and snapshot RAM for later encryptions."""
        self.key = np.asarray(key, dtype=np.uint8)
        self.uc.mem_write(self.symbols["g_key"].address, bytes(self.key))
        self._call("sca_set_key", record=False)
        self._ram_snapshot = bytes(self.uc.mem_read(RAM_BASE, RAM_SIZE))
        self._context = self.uc.context_save()  # registers too: every trace starts identically

    def run_trace_simulation(self, plaintext: np.ndarray, max_instructions: int = 0) -> Dict[str, Any]:
        """
        Encrypt one 16-byte block with the real firmware and return its execution trace.
        max_instructions > 0 stops early (e.g. once past the measured trace window); the
        returned ciphertext is then only meaningful for a complete run.
        """
        self.uc.mem_write(RAM_BASE, self._ram_snapshot)
        self.uc.context_restore(self._context)
        self.uc.mem_write(self.buf_addr, bytes(np.asarray(plaintext, dtype=np.uint8)))
        log = self._call("sca_encrypt", record=True, max_instructions=max_instructions)
        ciphertext = np.frombuffer(bytes(self.uc.mem_read(self.buf_addr, 16)), dtype=np.uint8).copy()

        offset = self.sample_offset(log)
        for evt in log:
            evt["sample"] = offset + evt["start_cycle"] * self.samples_per_cycle

        return {
            "is_simulated": True,
            "firmware": os.path.basename(self.elf_path),
            "total_instructions": len(log),
            "total_cycles": self.emulator.total_cycles,
            "execution_log": log,
            "ciphertext": ciphertext,
            "sample_offset": offset,
            "samples_per_cycle": self.samples_per_cycle,
        }

    # ------------------------------------------------------------------ timing
    def round1_sbox_lookups(self, log: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        The 16 round-1 SubBytes S-box reads, in execution order, each tagged with the AES
        state byte it substitutes (the state byte most recently loaded from g_buf).
        """
        lookups, last_state_byte = [], None
        for idx, evt in enumerate(log):
            for me in evt["mem_events"]:
                if me["access"] != "READ":
                    continue
                if self.buf_addr <= me["address"] < self.buf_addr + 16:
                    last_state_byte = me["address"] - self.buf_addr
                elif self.sbox_addr <= me["address"] < self.sbox_addr + 256:
                    lookups.append({"byte": last_state_byte, "event_index": idx,
                                    "start_cycle": evt["start_cycle"]})
            if len(lookups) == 16:
                break
        return lookups

    def sample_offset(self, log: List[Dict[str, Any]]) -> float:
        """Offset that puts the first round-1 S-box lookup on FIRST_SBOX_SAMPLE."""
        first = self.round1_sbox_lookups(log)[0]
        return self.first_sbox_sample - first["start_cycle"] * self.samples_per_cycle

    def instructions_until_sample(self, plaintext: np.ndarray, last_sample: float) -> int:
        """Number of instructions needed to cover the trace up to `last_sample`."""
        log = self.run_trace_simulation(plaintext)["execution_log"]
        return next((i for i, e in enumerate(log) if e["sample"] > last_sample), len(log))

    def cycle_to_sample(self, cycle: float, offset: float) -> float:
        return offset + cycle * self.samples_per_cycle
