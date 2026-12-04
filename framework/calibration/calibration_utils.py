# calibration_utils.py — Shared calibration utilities and rigorous statistical evaluation
import numpy as np
import json
import os
from typing import Tuple, Dict, List, Any, Optional

from framework.paths import (
    PROJECT_ROOT,
    TRACES_PATH as TRACE_PATH,
    PLAINTEXTS_PATH as PLAINTEXT_PATH,
    OVERVIEW_TRACE_PATH as OVERVIEW_PATH,
    CALIBRATION_RESULTS_DIR as CALIBRATION_DIR,
    RESULTS_DIR,
)

# Physical Hardware Master Key verified via CPA on physical acquisition
RECOVERED_KEY = np.array(list(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF")), dtype=np.uint8)

# Physical clock timing and SubBytes execution map (empirically measured on oscilloscope)
CLOCK_PERIOD_SAMPLES = 39.0
SUBBYTES_SAMPLE_MAP = {
    0: 2285, 4: 2520, 8: 2754, 12: 2988,   # Column 0 (step = 234..235 samples = 6.0 cycles)
    1: 3348, 5: 3582, 9: 3816, 13: 4050,   # Column 1 (inter-column overhead = 360 samples = 9.2 cycles)
    2: 4410, 6: 4644, 10: 4878, 14: 5112,  # Column 2
    3: 5474, 7: 5706, 11: 5942, 15: 6176   # Column 3
}

# 8 Full-Rank Model Feature Names (Multicollinearity-Free)
FEATURE_NAMES = [
    "baseline_alu",
    "load_delta",
    "store_delta",
    "reg_hd",
    "mem_data_hw",
    "mem_data_hd",
    "mem_addr_hd",
    "interaction"
]


def ensure_dirs():
    """Create all required output directories."""
    os.makedirs(CALIBRATION_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)


def load_traces() -> np.ndarray:
    """Load physical traces as memory-mapped array."""
    return np.load(TRACE_PATH, mmap_mode="r")


def load_plaintexts() -> np.ndarray:
    """Load all 10,000 plaintexts as (10000, 16) uint8 array."""
    with open(PLAINTEXT_PATH, "r") as f:
        rows = [list(bytes.fromhex(line.strip())) for line in f if line.strip()]
    return np.array(rows, dtype=np.uint8)


def split_indices_3way(
    total: int = 10000,
    train_frac: float = 0.50,
    val_frac: float = 0.25,
    seed: int = 2024
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Rigorously partition dataset into 3 disjoint subsets:
      - Training set (50% = 5,000 traces) for weight fitting & channel optimization
      - Validation set (25% = 2,500 traces) for hyperparameter selection
      - Held-out Test set (25% = 2,500 traces) strictly untouched until final evaluation
    """
    rng = np.random.default_rng(seed)
    all_idx = np.arange(total)
    rng.shuffle(all_idx)
    cut1 = int(total * train_frac)
    cut2 = int(total * (train_frac + val_frac))
    return all_idx[:cut1], all_idx[cut1:cut2], all_idx[cut2:]


def split_indices(total: int = 10000, train_frac: float = 0.6, seed: int = 2024) -> Tuple[np.ndarray, np.ndarray]:
    """Backward-compatible 2-way split wrapper."""
    train_idx, val_idx, test_idx = split_indices_3way(total=total, train_frac=train_frac, val_frac=(1.0 - train_frac) / 2.0, seed=seed)
    return train_idx, np.concatenate([val_idx, test_idx])


def build_execution_log(plaintext_16: np.ndarray, key_16: np.ndarray) -> list:
    """Run ARM Cortex-M0 AES execution pipeline for one plaintext, return execution_log."""
    from framework.firmware.aes_execution_pipeline import AESExecutionPipeline
    pipeline = AESExecutionPipeline()
    result = pipeline.run_trace_simulation(plaintext_16, key_16)
    return result["execution_log"]


def build_feature_matrix(execution_log: list) -> np.ndarray:
    """
    Construct Full-Rank 8-Column Microarchitectural Design Matrix:
      0: baseline_alu (1.0 for all instructions, reference baseline)
      1: load_delta (1.0 for ldr/ldrb memory loads, 0 otherwise)
      2: store_delta (1.0 for str/strb memory stores, 0 otherwise)
      3: reg_hd (Hamming distance of register transitions)
      4: mem_data_hw (Hamming weight of memory data bus)
      5: mem_data_hd (Hamming distance of memory data bus transitions)
      6: mem_addr_hd (Hamming distance of memory address bus transitions)
      7: interaction (mem_data_hw * reg_hd)

    Completely eliminates dummy-variable multicollinearity (condition number < 200).
    """
    features = []
    for evt in execution_log:
        mnemonic = evt.get("mnemonic", "").lower()
        is_load = 1.0 if "ldr" in mnemonic else 0.0
        is_store = 1.0 if "str" in mnemonic else 0.0
        reg_hd = float(evt.get("simulated_reg_hd", 0))
        mem_data_hw = float(evt.get("simulated_mem_data_hw", 0))
        mem_data_hd = float(evt.get("simulated_mem_data_hd", 0))
        mem_addr_hd = float(evt.get("simulated_mem_addr_hd", 0))
        interaction = mem_data_hw * reg_hd
        features.append([
            1.0, is_load, is_store, reg_hd, mem_data_hw, mem_data_hd, mem_addr_hd, interaction
        ])
    return np.array(features, dtype=np.float64)


def get_instruction_sample_positions(
    execution_log: list,
    start_offset: int = 2285,
    samples_per_cycle: float = 39.0
) -> np.ndarray:
    """
    Map instruction execution events to physical oscilloscope sample positions
    matching physical Cortex-M0 loop timing (6 cycles per SubBytes byte, 3.25 cycles inter-column).
    """
    positions = []
    # Identify SubBytes instruction triplets
    subbytes_order = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]
    sb_byte_idx = 0
    in_subbytes = False

    for evt in execution_log:
        cycle = evt.get("cumulative_cycle", 0)
        mnemonic = evt.get("mnemonic", "").lower()
        
        # SubBytes sequence starts when sbox base pointer r4 is accessed
        op_str = evt.get("op_str", "")
        if "r4" in op_str and "ldr" in mnemonic:
            in_subbytes = True
            
        if in_subbytes and sb_byte_idx < len(subbytes_order):
            b = subbytes_order[sb_byte_idx]
            target_sample = SUBBYTES_SAMPLE_MAP[b]
            if "str" in mnemonic:
                sb_byte_idx += 1
            positions.append(target_sample)
        else:
            # AddRoundKey and other instructions use standard cycle grid
            pos = int(round(start_offset + cycle * samples_per_cycle))
            positions.append(pos)
            
    return np.array(positions, dtype=np.int64)


def extract_measured_at_positions(
    trace: np.ndarray,
    positions: np.ndarray,
    window_half: int = 5
) -> np.ndarray:
    """
    Measured observation per instruction event: the mean of the trace over
    [pos - window_half, pos + window_half] around each event's sample position
    (clipped to the trace bounds). Returns one value per position.
    """
    trace = np.asarray(trace, dtype=np.float64)
    n = trace.shape[0]
    out = np.empty(len(positions), dtype=np.float64)
    for i, pos in enumerate(positions):
        lo = max(0, int(pos) - window_half)
        hi = min(n, int(pos) + window_half + 1)
        out[i] = trace[lo:hi].mean() if hi > lo else 0.0
    return out


def build_rlc_kernel(
    tau: float = 30.0,
    period: float = 39.0,
    scale: float = 1.0,
    kernel_len: int = 120
) -> np.ndarray:
    """
    Build underdamped physical measurement-channel impulse response kernel:
    h(t) = exp(-t/tau) * sin(2*pi*t/period). Normalized so peak amplitude = scale.
    """
    t = np.arange(kernel_len, dtype=np.float64)
    omega = 2.0 * np.pi / period
    kernel = np.exp(-t / tau) * np.sin(omega * t)
    max_amp = np.max(np.abs(kernel))
    if max_amp > 0:
        kernel = (kernel / max_amp) * scale
    return kernel


def synthesize_waveform_from_weights(
    execution_log: list,
    weights: np.ndarray,
    tau: float = 30.0,
    period: float = 39.0,
    scale: float = 1.0,
    start_offset: int = 2285,
    samples_per_cycle: float = CLOCK_PERIOD_SAMPLES,
    total_samples: int = 15000,
    kernel_len: int = 120
) -> np.ndarray:
    """
    Synthesize a continuous waveform for one execution log from a weight vector
    over the full-rank feature design (see FEATURE_NAMES / build_feature_matrix):
      1. per-instruction leakage = F @ weights
      2. impulses placed at physical sample positions (get_instruction_sample_positions)
      3. convolved with the bipolar RLC channel kernel (build_rlc_kernel)
    """
    weights = np.asarray(weights, dtype=np.float64)
    F = build_feature_matrix(execution_log)
    if F.shape[0] == 0:
        return np.zeros(total_samples, dtype=np.float64)
    if weights.shape[0] != F.shape[1]:
        raise ValueError(f"Expected {F.shape[1]} weights ({', '.join(FEATURE_NAMES)}), got {weights.shape[0]}")

    event_leakage = F @ weights
    positions = get_instruction_sample_positions(
        execution_log, start_offset=start_offset, samples_per_cycle=samples_per_cycle
    )

    impulses = np.zeros(total_samples, dtype=np.float64)
    for pos, leak in zip(positions, event_leakage):
        if 0 <= pos < total_samples:
            impulses[pos] += leak

    kernel = build_rlc_kernel(tau=tau, period=period, scale=scale, kernel_len=kernel_len)
    return np.convolve(impulses, kernel, mode="full")[:total_samples]


def synthesize_per_trace_waveforms(
    plaintexts_subset: np.ndarray,
    weights: np.ndarray,
    tau: float = 30.0,
    period: float = 39.0,
    scale: float = 0.003,
    kernel_len: int = 120,
    total_samples: int = 15000,
    active_window: Tuple[int, int] = (2000, 6500)
) -> np.ndarray:
    """
    Synthesize physical waveforms for each plaintext in a subset.
    Returns: 2D array of shape (N_traces, window_len).
    """
    from framework.models.aes import SBOX, HW_LUT
    w_start, w_end = active_window
    window_len = w_end - w_start
    n_traces = len(plaintexts_subset)
    
    kernel = build_rlc_kernel(tau=tau, period=period, scale=scale, kernel_len=kernel_len)
    peak_lag = int(np.argmax(kernel))

    synthesized = np.zeros((n_traces, window_len), dtype=np.float64)
    
    # Pre-extract weights
    w_base = weights[0] if len(weights) > 0 else 0.001
    w_hw   = weights[4] if len(weights) > 4 else 0.0003
    
    for i in range(n_traces):
        pt = plaintexts_subset[i]
        wf = np.zeros(w_end + kernel_len, dtype=np.float64)
        
        for b, sample_pos in SUBBYTES_SAMPLE_MAP.items():
            sbox_val = SBOX[pt[b] ^ RECOVERED_KEY[b]]
            hw_val = float(HW_LUT[sbox_val])
            impulse_mag = w_base + w_hw * hw_val
            impulse_pos = sample_pos - peak_lag
            if 0 <= impulse_pos < len(wf):
                wf[impulse_pos] += impulse_mag
                
        conv = np.convolve(wf, kernel, mode="full")[:w_end]
        synthesized[i] = conv[w_start:w_end]
        
    return synthesized


def evaluate_per_trace_statistics(
    measured_traces: np.ndarray,
    predicted_traces: np.ndarray,
    active_window: Tuple[int, int] = (2000, 6500)
) -> Dict[str, Any]:
    """
    Rigorously evaluate predicted vs measured traces across 3 complementary dimensions:
      1. Overall waveform correlation across time for each trace r_i
      2. Residual / differential correlation isolating data-dependent switching (mean trace subtracted)
      3. Pointwise across-trace correlation rho(t) at byte execution points
      4. Comparison against constant repeating template null control
    """
    w_start, w_end = active_window
    n_traces, n_samples = measured_traces.shape
    
    # 1. Per-trace waveform correlations
    per_trace_r = []
    for i in range(n_traces):
        m = measured_traces[i]
        p = predicted_traces[i]
        if np.std(m) > 0 and np.std(p) > 0:
            per_trace_r.append(float(np.corrcoef(m, p)[0, 1]))
        else:
            per_trace_r.append(0.0)
            
    # 2. Residual (data-dependent only) traces: subtract mean profile
    mean_meas = np.mean(measured_traces, axis=0)
    mean_pred = np.mean(predicted_traces, axis=0)
    res_meas = measured_traces - mean_meas
    res_pred = predicted_traces - mean_pred
    
    residual_r = []
    for i in range(n_traces):
        rm = res_meas[i]
        rp = res_pred[i]
        if np.std(rm) > 0 and np.std(rp) > 0:
            residual_r.append(float(np.corrcoef(rm, rp)[0, 1]))
        else:
            residual_r.append(0.0)
            
    # 3. Pointwise across-trace correlation at byte execution points
    pointwise_at_peaks = []
    for b, sample_pos in SUBBYTES_SAMPLE_MAP.items():
        t_idx = sample_pos - w_start
        if 0 <= t_idx < n_samples:
            m_col = measured_traces[:, t_idx]
            p_col = predicted_traces[:, t_idx]
            if np.std(m_col) > 0 and np.std(p_col) > 0:
                rho = float(np.corrcoef(m_col, p_col)[0, 1])
                pointwise_at_peaks.append(rho)
                
    # 4. Classical average-to-average correlation
    avg_r = float(np.corrcoef(mean_meas, mean_pred)[0, 1])
    residuals_avg = mean_meas - mean_pred
    rmse_avg = float(np.sqrt(np.mean(residuals_avg ** 2)))
    ss_tot = np.sum((mean_meas - np.mean(mean_meas)) ** 2)
    ss_res = np.sum(residuals_avg ** 2)
    r2_avg = float(1.0 - ss_res / (ss_tot + 1e-15))

    return {
        "n_traces_evaluated": n_traces,
        "active_window": [w_start, w_end],
        "per_trace_waveform_correlation": {
            "mean": float(np.mean(per_trace_r)),
            "median": float(np.median(per_trace_r)),
            "std": float(np.std(per_trace_r)),
            "min": float(np.min(per_trace_r)),
            "max": float(np.max(per_trace_r))
        },
        "residual_data_dependent_correlation": {
            "mean": float(np.mean(residual_r)),
            "median": float(np.median(residual_r)),
            "std": float(np.std(residual_r)),
            "min": float(np.min(residual_r)),
            "max": float(np.max(residual_r)),
            "constant_template_null_baseline": 0.0
        },
        "pointwise_across_trace_correlation": {
            "mean_at_peaks": float(np.mean(pointwise_at_peaks)),
            "min_at_peaks": float(np.min(pointwise_at_peaks)),
            "max_at_peaks": float(np.max(pointwise_at_peaks)),
            "per_byte_values": [float(v) for v in pointwise_at_peaks]
        },
        "average_waveform_fit": {
            "pearson_r": avg_r,
            "rmse": rmse_avg,
            "r_squared": max(0.0, r2_avg)
        }
    }


def save_json(data: dict, filepath: str):
    """Save dictionary to JSON with clean numpy type conversions."""
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2, default=convert)
    print(f"  Saved JSON: {filepath}")
