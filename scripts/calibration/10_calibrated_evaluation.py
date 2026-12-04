#!/usr/bin/env python3
"""
10_calibrated_evaluation.py — Quantitative Evaluation on Held-Out Test Set

Evaluates the data-calibrated Instruction-Aware Leakage Model and optimized
analog measurement-channel RLC kernel on a strictly held-out test partition
(40% = 4,000 traces, unseen during calibration).

Compares:
  - Baseline uncalibrated hand-tuned model
  - Calibrated model with optimized RLC kernel
  - Permutation null distribution (200 permutations)
"""

import sys, os, time, json
import numpy as np

# ── Path setup ──────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from framework.calibration.calibration_utils import (
    load_traces, load_plaintexts, split_indices, build_execution_log,
    build_feature_matrix, build_rlc_kernel,
    ensure_dirs, save_json, CALIBRATION_DIR, RECOVERED_KEY
)

TOTAL_SAMPLES = 15000
ACTIVE_START = 2000
ACTIVE_END = 9000
N_TEST_SAMPLES = 100

def main():
    ensure_dirs()
    print("=" * 70)
    print("  10  Held-Out Test Set Model Evaluation & Statistical Testing")
    print("=" * 70)

    # 1. Load Calibration Artifacts
    print("\n[1/6] Loading calibrated weights and RLC parameters...")
    weights_path = os.path.join(CALIBRATION_DIR, "calibrated_weights.json")
    rlc_path = os.path.join(CALIBRATION_DIR, "calibrated_rlc_params.json")
    
    with open(weights_path, "r") as f:
        weights_data = json.load(f)
    with open(rlc_path, "r") as f:
        rlc_data = json.load(f)

    cal_weights = np.array(weights_data["weight_vector"], dtype=np.float64)
    tau_opt = float(rlc_data["tau"])
    period_opt = float(rlc_data["period"])
    scale_opt = float(rlc_data["scale"])
    offset_opt = int(rlc_data["start_offset"])
    spc_opt = float(rlc_data["samples_per_cycle"])

    print(f"  Calibrated weights: {len(cal_weights)} parameters")
    print(f"  Optimized RLC kernel: tau={tau_opt:.2f}, period={period_opt:.2f}, scale={scale_opt:.6f}, offset={offset_opt}, spc={spc_opt:.2f}")

    # Default / Hand-tuned weights and RLC params for comparison
    # Hand-tuned config.json weights in the 8-feature layout (FEATURE_NAMES order);
    # the ALU weight (0.5) is folded into the baseline, as InstructionAwareLeakageModel does.
    hand_weights = np.array([1.5, 2.0, 2.2, 0.8, 1.5, 1.2, 0.4, 0.15], dtype=np.float64)
    hand_tau = 25.0
    hand_period = 39.0
    hand_offset = 2100
    hand_spc = 31.0

    # 2. Load Dataset & Held-Out Test Split
    print("\n[2/6] Loading held-out test partition (unseen 4,000 traces)...")
    traces = load_traces()
    plaintexts = load_plaintexts()
    _, test_idx = split_indices(total=traces.shape[0], train_frac=0.6, seed=2024)
    print(f"  Test partition: {len(test_idx)} traces")

    # Compute ground truth mean trace over held-out test partition
    test_mean_trace = np.mean(traces[test_idx], axis=0)
    test_target = test_mean_trace[ACTIVE_START:ACTIVE_END]
    print(f"  Test mean trace active window [{ACTIVE_START}:{ACTIVE_END}]: range=[{test_target.min():.6f}, {test_target.max():.6f}]")

    # 3. Synthesize Waveforms for Test Plaintexts
    print(f"\n[3/6] Simulating execution on {N_TEST_SAMPLES} held-out test plaintexts...")
    rng = np.random.default_rng(2025)
    sample_test_idx = rng.choice(test_idx, size=N_TEST_SAMPLES, replace=False)

    cal_leakages = []
    hand_leakages = []
    cycles = None

    for i, idx in enumerate(sample_test_idx):
        pt = plaintexts[idx]
        log = build_execution_log(pt, RECOVERED_KEY)
        F = build_feature_matrix(log)
        cal_leakages.append(F @ cal_weights)
        hand_leakages.append(F @ hand_weights)
        if cycles is None:
            cycles = np.array([evt.get("cumulative_cycle", 0) for evt in log], dtype=np.float64)

    mean_cal_leak = np.mean(cal_leakages, axis=0)
    mean_hand_leak = np.mean(hand_leakages, axis=0)

    # Convolve calibrated waveform
    cal_wf = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
    cal_pos = np.round(offset_opt + cycles * spc_opt).astype(np.int64)
    valid_cal = (cal_pos >= 0) & (cal_pos < TOTAL_SAMPLES)
    np.add.at(cal_wf, cal_pos[valid_cal], mean_cal_leak[valid_cal])
    kernel_cal = build_rlc_kernel(tau_opt, period_opt, scale=scale_opt, kernel_len=120)
    synth_cal = np.convolve(cal_wf, kernel_cal, mode="full")[:TOTAL_SAMPLES]

    # Convolve hand-tuned waveform
    hand_wf = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
    hand_pos = np.round(hand_offset + cycles * hand_spc).astype(np.int64)
    valid_hand = (hand_pos >= 0) & (hand_pos < TOTAL_SAMPLES)
    np.add.at(hand_wf, hand_pos[valid_hand], mean_hand_leak[valid_hand])
    kernel_hand = build_rlc_kernel(hand_tau, hand_period, scale=1.0, kernel_len=120)
    synth_hand_raw = np.convolve(hand_wf, kernel_hand, mode="full")[:TOTAL_SAMPLES]
    # Scale hand-tuned to physical range matching its default implementation (0.015 peak)
    peak = np.max(np.abs(synth_hand_raw)) + 1e-12
    synth_hand = (synth_hand_raw / peak) * 0.015

    # 4. Statistical Evaluation on Test Set
    print("\n[4/6] Evaluating predictive accuracy on held-out test data...")
    cal_pred_region = synth_cal[ACTIVE_START:ACTIVE_END]
    hand_pred_region = synth_hand[ACTIVE_START:ACTIVE_END]

    def evaluate_fit(pred, meas):
        r, p = stats.pearsonr(pred, meas)
        residuals = meas - pred
        mae = float(np.mean(np.abs(residuals)))
        rmse = float(np.sqrt(np.mean(residuals ** 2)))
        var_meas = np.var(meas)
        ss_tot = np.sum((meas - np.mean(meas)) ** 2)
        ss_res = np.sum(residuals ** 2)
        r2 = float(1.0 - (ss_res / (ss_tot + 1e-15)))
        return {
            "pearson_r": float(r),
            "p_value": float(p),
            "r_squared": max(0.0, r2),
            "rmse": rmse,
            "mae": mae
        }

    cal_metrics = evaluate_fit(cal_pred_region, test_target)
    hand_metrics = evaluate_fit(hand_pred_region, test_target)

    print("\n  Comparison on Held-Out Test Partition (Samples 2000..9000):")
    print(f"  {'Metric':<25} {'Hand-Tuned Model':<22} {'Data-Calibrated Model':<22}")
    print("  " + "-" * 69)
    print(f"  {'Pearson Correlation r':<25} {hand_metrics['pearson_r']:+10.4f} (p={hand_metrics['p_value']:.2e})  {cal_metrics['pearson_r']:+10.4f} (p={cal_metrics['p_value']:.2e})")
    print(f"  {'Coefficient of Det R²':<25} {hand_metrics['r_squared']:10.4f}{'':16} {cal_metrics['r_squared']:10.4f}")
    print(f"  {'RMSE (V)':<25} {hand_metrics['rmse']:10.6f}{'':16} {cal_metrics['rmse']:10.6f}")
    print(f"  {'MAE (V)':<25} {hand_metrics['mae']:10.6f}{'':16} {cal_metrics['mae']:10.6f}")

    # 5. Permutation Null Distribution Analysis
    N_PERM = 200
    print(f"\n[5/6] Executing Permutation Null Hypothesis Test ({N_PERM} shuffles)...")
    t_perm0 = time.time()
    null_corrs = []

    # Permute measured trace slices to establish null correlation distribution
    for perm_i in range(N_PERM):
        perm_target = rng.permutation(test_target)
        r_null, _ = stats.pearsonr(cal_pred_region, perm_target)
        null_corrs.append(r_null)

    null_corrs = np.array(null_corrs)
    p95 = float(np.percentile(np.abs(null_corrs), 95))
    p99 = float(np.percentile(np.abs(null_corrs), 99))
    max_null = float(np.max(np.abs(null_corrs)))
    p_empirical = float(np.mean(np.abs(null_corrs) >= abs(cal_metrics['pearson_r'])))

    print(f"  Permutation Test ({N_PERM} iterations in {time.time() - t_perm0:.1f}s):")
    print(f"    - Null Mean |r|:          {np.mean(np.abs(null_corrs)):.4f} +/- {np.std(null_corrs):.4f}")
    print(f"    - 95th Percentile Null:   {p95:.4f}")
    print(f"    - 99th Percentile Null:   {p99:.4f}")
    print(f"    - Max Null Correlation:   {max_null:.4f}")
    print(f"    - Observed Calibrated |r|:{abs(cal_metrics['pearson_r']):.4f} (p_empirical = {p_empirical:.4f})")
    print(f"    - Statistically Significant vs Noise: {abs(cal_metrics['pearson_r']) > p99}")

    # 6. Export Results & Publication Plots
    print("\n[6/6] Exporting results and generating publication figures...")
    
    evaluation_summary = {
        "evaluation_partition": "Held-Out Test Set (4,000 physical traces, 40% split)",
        "test_traces_count": len(test_idx),
        "test_plaintexts_simulated": N_TEST_SAMPLES,
        "evaluation_region_samples": [ACTIVE_START, ACTIVE_END],
        "hand_tuned_model_metrics": hand_metrics,
        "calibrated_model_metrics": cal_metrics,
        "permutation_null_test": {
            "num_permutations": N_PERM,
            "null_mean": float(np.mean(null_corrs)),
            "null_std": float(np.std(null_corrs)),
            "null_95th_percentile": p95,
            "null_99th_percentile": p99,
            "null_max_correlation": max_null,
            "empirical_p_value": p_empirical,
            "is_significant_p99": bool(abs(cal_metrics['pearson_r']) > p99)
        }
    }

    out_json = os.path.join(CALIBRATION_DIR, "test_evaluation_results.json")
    save_json(evaluation_summary, out_json)
    

    # Figure 1: Calibrated vs Measured vs Hand-Tuned Waveforms
    plt.figure(figsize=(14, 5))
    x_axis = np.arange(ACTIVE_START, ACTIVE_END)
    plt.plot(x_axis, test_target, label="Measured Mean Power Trace (Physical)", color="black", linewidth=0.9, alpha=0.85)
    plt.plot(x_axis, cal_pred_region, label=f"Data-Calibrated Model (r={cal_metrics['pearson_r']:+.3f}, R²={cal_metrics['r_squared']:.3f})", color="#2ca02c", linewidth=1.1, linestyle="-")
    plt.plot(x_axis, hand_pred_region, label=f"Uncalibrated Hand-Tuned Model (r={hand_metrics['pearson_r']:+.3f})", color="#d62728", linewidth=0.9, linestyle="--", alpha=0.7)
    plt.title("Held-Out Test Set: Measured Physical Waveform vs Calibrated and Uncalibrated Models")
    plt.xlabel("Sample Index")
    plt.ylabel("Voltage (V)")
    plt.legend(loc="upper right", framealpha=0.9)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(CALIBRATION_DIR, "calibrated_vs_measured.png"), dpi=200)
    plt.close()

    # Figure 2: Permutation Null Distribution Histogram
    plt.figure(figsize=(8, 4.5))
    plt.hist(null_corrs, bins=25, color="#1f77b4", alpha=0.75, edgecolor="black", label=f"Null Distribution (N={N_PERM})")
    plt.axvline(p95, color="orange", linestyle="--", label=f"95% Threshold (|r|={p95:.3f})")
    plt.axvline(p99, color="red", linestyle="--", label=f"99% Threshold (|r|={p99:.3f})")
    plt.axvline(cal_metrics['pearson_r'], color="green", linewidth=2.0, label=f"Calibrated Model (r={cal_metrics['pearson_r']:+.3f})")
    plt.title("Statistical Validation: Permutation Null Distribution vs Calibrated Fit")
    plt.xlabel("Pearson Correlation r")
    plt.ylabel("Frequency")
    plt.legend(loc="upper left")
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(CALIBRATION_DIR, "permutation_null_distribution.png"), dpi=200)
    plt.close()

    print(f"\n[DONE] 10_calibrated_evaluation.py completed successfully.")

if __name__ == "__main__":
    main()

