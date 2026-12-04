"""
Test Vector Leakage Assessment (TVLA) Module for Side-Channel Analysis.
Implements Welch's t-test leakage detection in accordance with ISO/IEC 17825 and CRI guidelines.

Supports:
1. Physical trace TVLA (partitioning by data condition or fixed-vs-random).
2. Instruction-level simulated TVLA using the Cortex-M0 emulator and waveform synthesizer.
"""

import numpy as np
from typing import Tuple, Dict, Any, Optional

class TVLAEngine:
    """
    Computes Welch's two-sample t-test across time samples to detect side-channel leakage.
    Threshold: |t| > 4.5 corresponds to p < 1e-5 (statistically significant leakage).
    """

    LEAKAGE_THRESHOLD = 4.5

    @staticmethod
    def compute_welch_ttest(group_a: np.ndarray, group_b: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Calculates sample-wise Welch's t-statistic between two groups of traces.
        
        Args:
            group_a: 2D array of shape (N_a, num_samples)
            group_b: 2D array of shape (N_b, num_samples)
            
        Returns:
            t_values: 1D array of shape (num_samples,) containing t-statistics.
            summary: Dictionary with peak |t|, max leaking sample, and leakage status.
        """
        n_a = group_a.shape[0]
        n_b = group_b.shape[0]

        if n_a < 2 or n_b < 2:
            raise ValueError(f"Each group must have at least 2 traces (got {n_a} and {n_b})")

        # Mean and variance for each group
        mean_a = np.mean(group_a, axis=0)
        mean_b = np.mean(group_b, axis=0)
        var_a = np.var(group_a, axis=0, ddof=1)
        var_b = np.var(group_b, axis=0, ddof=1)

        # Standard error of the difference
        denom = np.sqrt((var_a / n_a) + (var_b / n_b) + 1e-15)
        t_values = (mean_a - mean_b) / denom

        abs_t = np.abs(t_values)
        max_idx = int(np.argmax(abs_t))
        max_t = float(abs_t[max_idx])
        leaking_samples = int(np.sum(abs_t > TVLAEngine.LEAKAGE_THRESHOLD))

        summary = {
            "n_group_a": n_a,
            "n_group_b": n_b,
            "num_samples": group_a.shape[1],
            "max_abs_t": max_t,
            "max_leaking_sample": max_idx,
            "num_leaking_samples": leaking_samples,
            "percentage_leaking": (leaking_samples / group_a.shape[1]) * 100.0,
            "is_leaking": max_t > TVLAEngine.LEAKAGE_THRESHOLD,
            "threshold": TVLAEngine.LEAKAGE_THRESHOLD
        }

        return t_values, summary

    @staticmethod
    def run_simulated_fixed_vs_random_tvla(
        assembly_code: str,
        n_traces: int = 100,
        fixed_plaintext: bytes = bytes.fromhex("0123456789ABCDEFFEDCBA9876543210"),
        key: bytes = bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"),
        samples_per_cycle: float = 31.0,
        noise_std: float = 0.001
    ) -> Tuple[np.ndarray, Dict[str, Any], np.ndarray, np.ndarray]:
        """
        Executes an instruction-aware simulated TVLA on a firmware snippet.
        Generates N fixed-plaintext traces and N random-plaintext traces.
        """
        from framework.firmware.cortex_m0_emulator import CortexM0Emulator
        from framework.models.instruction_leakage_model import InstructionAwareLeakageModel
        from framework.waveform.leakage_generator import PredictedLeakageGenerator
        from framework.models.aes import SBOX

        emu = CortexM0Emulator()
        leakage_model = InstructionAwareLeakageModel()
        generator = PredictedLeakageGenerator(samples_per_cycle=samples_per_cycle)

        state_addr = 0x20000000
        key_addr   = 0x20000040
        sbox_addr  = 0x20000100

        rng = np.random.default_rng(42)

        # 1. Simulate Fixed Plaintext traces
        fixed_waveforms = []
        for _ in range(n_traces):
            init_regs = {"r0": state_addr, "r3": key_addr, "r4": sbox_addr, "sp": 0x20001000}
            init_mem = {state_addr: fixed_plaintext, key_addr: key, sbox_addr: bytes(SBOX)}
            log = emu.run_assembly(assembly_code, initial_regs=init_regs, initial_mem=init_mem)
            wave = generator.synthesize_continuous_waveform(log, leakage_model, start_sample_offset=100, total_samples=1200)
            noise = rng.normal(0, noise_std, size=wave.shape)
            fixed_waveforms.append(wave + noise)

        # 2. Simulate Random Plaintext traces
        random_waveforms = []
        for _ in range(n_traces):
            rand_pt = rng.bytes(16)
            init_regs = {"r0": state_addr, "r3": key_addr, "r4": sbox_addr, "sp": 0x20001000}
            init_mem = {state_addr: rand_pt, key_addr: key, sbox_addr: bytes(SBOX)}
            log = emu.run_assembly(assembly_code, initial_regs=init_regs, initial_mem=init_mem)
            wave = generator.synthesize_continuous_waveform(log, leakage_model, start_sample_offset=100, total_samples=1200)
            noise = rng.normal(0, noise_std, size=wave.shape)
            random_waveforms.append(wave + noise)

        fixed_mat = np.array(fixed_waveforms)
        random_mat = np.array(random_waveforms)

        t_values, summary = TVLAEngine.compute_welch_ttest(fixed_mat, random_mat)
        return t_values, summary, fixed_mat, random_mat

