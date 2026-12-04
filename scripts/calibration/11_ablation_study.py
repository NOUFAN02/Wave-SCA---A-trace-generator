#!/usr/bin/env python3
"""
11_ablation_study.py — Systematic Model Ablation & Contribution Analysis

Quantifies the incremental contribution of each framework innovation:
  - Model A: Standard Textbook Model (Memory Data Bus HW only)
  - Model B: Instruction-Aware Model (HW + Opcode Type Baselines)
  - Model C: Full Microarchitectural Model (8 full-rank params, default RLC kernel)
  - Model D: Complete Two-Stage Framework (8 full-rank params + Optimized RLC Channel)

All models are evaluated on the held-out test partition (4,000 unseen traces).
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
    ensure_dirs, save_json, CALIBRATION_DIR, RECOVERED_KEY, FEATURE_NAMES
)

TOTAL_SAMPLES = 15000
ACTIVE_START = 2000
ACTIVE_END = 9000
N_TEST_SAMPLES = 100

def main():
    ensure_dirs()
    print("=" * 70)
    print("  11  Systematic Ablation Study & Component Contribution")
    print("=" * 70)

    # 1. Load Calibration Parameters
    print("\n[1/5] Loading calibrated weights and kernel parameters...")
    weights_path = os.path.join(CALIBRATION_DIR, "calibrated_weights.json")
    rlc_path = os.path.join(CALIBRATION_DIR, "calibrated_rlc_params.json")
    
    with open(weights_path, "r") as f:
        weights_data = json.load(f)
    with open(rlc_path, "r") as f:
        rlc_data = json.load(f)

    full_weights = np.array(weights_data["weight_vector"], dtype=np.float64)
    tau_opt = float(rlc_data["tau"])
    period_opt = float(rlc_data["period"])
    scale_opt = float(rlc_data["scale"])
    offset_opt = int(rlc_data["start_offset"])
    spc_opt = float(rlc_data["samples_per_cycle"])

    # Default RLC parameters for unoptimized channel comparison
    tau_default = 25.0
    period_default = 39.0
    offset_default = 2100
    spc_default = 31.0
    scale_default = 0.015

    # 2. Define the 4 Ablation Model Weight Configurations
    # Weight indices follow FEATURE_NAMES (8-feature full-rank layout)
    col = {name: i for i, name in enumerate(FEATURE_NAMES)}

    def subset_weights(names):
        w = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
        for n in names:
            w[col[n]] = full_weights[col[n]]
        return w

    # Model A: HW-only (baseline + mem_data_hw)
    weights_A = subset_weights(["baseline_alu", "mem_data_hw"])

    # Model B: HW + Instruction Type (baseline/ALU + load + store + mem_data_hw)
    weights_B = subset_weights(["baseline_alu", "load_delta", "store_delta", "mem_data_hw"])

    # Model C: Full parameter set with default RLC
    weights_C = full_weights.copy()

    # Model D: Full parameter set with optimized RLC
    weights_D = full_weights.copy()

    # 3. Load Held-Out Test Data
    print("\n[2/5] Preparing held-out test evaluation traces (unseen 4,000 traces)...")
    traces = load_traces()
    plaintexts = load_plaintexts()
    _, test_idx = split_indices(total=traces.shape[0], train_frac=0.6, seed=2024)

    test_mean = np.mean(traces[test_idx], axis=0)
    target = test_mean[ACTIVE_START:ACTIVE_END]

    # 4. Generate Predictions for Each Model
    print(f"\n[3/5] Synthesizing waveforms on {N_TEST_SAMPLES} test plaintexts across 4 models...")
    rng = np.random.default_rng(2025)
    sample_test_idx = rng.choice(test_idx, size=N_TEST_SAMPLES, replace=False)

    logs = []
    features_list = []
    cycles = None

    for idx in sample_test_idx:
        pt = plaintexts[idx]
        log = build_execution_log(pt, RECOVERED_KEY)
        F = build_feature_matrix(log)
        logs.append(log)
        features_list.append(F)
        if cycles is None:
            cycles = np.array([evt.get("cumulative_cycle", 0) for evt in log], dtype=np.float64)

    F_mean = np.mean(features_list, axis=0)  # (n_events, len(FEATURE_NAMES))

    def synthesize_model_waveform(weights, tau, period, scale, offset, spc):
        discrete_leak = F_mean @ weights
        wf = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
        pos = np.round(offset + cycles * spc).astype(np.int64)
        valid = (pos >= 0) & (pos < TOTAL_SAMPLES)
        np.add.at(wf, pos[valid], discrete_leak[valid])
        kernel = build_rlc_kernel(tau, period, scale=scale, kernel_len=120)
        conv_wf = np.convolve(wf, kernel, mode="full")[:TOTAL_SAMPLES]
        return conv_wf

    # Synthesize all 4 models
    wf_A = synthesize_model_waveform(weights_A, tau_default, period_default, scale_default, offset_default, spc_default)
    wf_B = synthesize_model_waveform(weights_B, tau_default, period_default, scale_default, offset_default, spc_default)
    wf_C = synthesize_model_waveform(weights_C, tau_default, period_default, scale_default, offset_default, spc_default)
    wf_D = synthesize_model_waveform(weights_D, tau_opt, period_opt, scale_opt, offset_opt, spc_opt)

    models = [
        ("Model A: Textbook HW-Only", wf_A, "HW only (standard SCA baseline)"),
        ("Model B: HW + Instruction Type", wf_B, "HW + microarchitectural opcode offsets"),
        ("Model C: Full 8-Param Digital", wf_C, "Full digital model + default RLC"),
        ("Model D: Two-Stage Framework", wf_D, "Full digital model + optimized RLC channel")
    ]

    # 5. Evaluate and Compare Metrics
    print("\n[4/5] Evaluating goodness-of-fit metrics across ablation stages...")
    results = []

    for name, wf, desc in models:
        pred = wf[ACTIVE_START:ACTIVE_END]
        r, p = stats.pearsonr(pred, target)
        residuals = target - pred
        rmse = float(np.sqrt(np.mean(residuals ** 2)))
        mae = float(np.mean(np.abs(residuals)))
        ss_tot = np.sum((target - np.mean(target)) ** 2)
        ss_res = np.sum(residuals ** 2)
        r2 = float(1.0 - (ss_res / (ss_tot + 1e-15)))

        results.append({
            "model_name": name,
            "description": desc,
            "pearson_r": float(r),
            "p_value": float(p),
            "r_squared": max(0.0, r2),
            "rmse": rmse,
            "mae": mae
        })

    print("\n" + "=" * 80)
    print("                      ABLATION STUDY COMPARISON TABLE")
    print("=" * 80)
    print(f"{'Model Configuration':<35} {'Pearson r':<14} {'RMSE (V)':<14} {'MAE (V)':<12}")
    print("-" * 80)
    for res in results:
        print(f"{res['model_name']:<35} {res['pearson_r']:+8.4f}      {res['rmse']:.6f}      {res['mae']:.6f}")
    print("-" * 80)

    # Compute incremental contributions
    delta_AB = results[1]["pearson_r"] - results[0]["pearson_r"]
    delta_BC = results[2]["pearson_r"] - results[1]["pearson_r"]
    delta_CD = results[3]["pearson_r"] - results[2]["pearson_r"]
    total_gain = results[3]["pearson_r"] - results[0]["pearson_r"]

    print("\nIncremental Correlation Improvements:")
    print(f"  Stage 1 (HW -> +Opcode Type)         : Δr = {delta_AB:+8.4f}")
    print(f"  Stage 2 (+Opcode -> +Full Dynamics)  : Δr = {delta_BC:+8.4f}")
    print(f"  Stage 3 (+Full Digital -> +RLC Kernel): Δr = {delta_CD:+8.4f}")
    print(f"  Total Framework Gain (A -> D)        : Δr = {total_gain:+8.4f}")

    # 6. Save JSON & Export Publication Figures
    print("\n[5/5] Exporting results and generating publication figures...")
    
    ablation_summary = {
        "evaluation_partition": "Held-Out Test Set (4,000 traces)",
        "evaluation_window": [ACTIVE_START, ACTIVE_END],
        "models": results,
        "incremental_contributions": {
            "delta_r_instruction_type": delta_AB,
            "delta_r_switching_dynamics": delta_BC,
            "delta_r_rlc_channel_optimization": delta_CD,
            "total_pearson_r_gain": total_gain
        }
    }

    out_json = os.path.join(CALIBRATION_DIR, "ablation_results.json")
    save_json(ablation_summary, out_json)
    


    # Figure 1: Bar chart comparing Pearson r and RMSE across models
    fig, ax1 = plt.subplots(figsize=(10, 5))
    x_pos = np.arange(len(models))
    labels = ["Model A\n(HW-Only)", "Model B\n(+Opcode Type)", "Model C\n(+Dynamics)", "Model D\n(+RLC Channel)"]
    r_vals = [res["pearson_r"] for res in results]
    rmse_vals = [res["rmse"] * 1000 for res in results]  # in mV

    width = 0.35
    rects1 = ax1.bar(x_pos - width/2, r_vals, width, label="Pearson Correlation r", color="#1f77b4", alpha=0.85, edgecolor="black")
    ax1.set_ylabel("Pearson Correlation r", color="#1f77b4")
    ax1.tick_params(axis='y', labelcolor="#1f77b4")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels, fontsize=10)
    ax1.set_ylim(-0.1, max(r_vals) * 1.3)

    ax2 = ax1.twinx()
    rects2 = ax2.bar(x_pos + width/2, rmse_vals, width, label="RMSE (mV)", color="#ff7f0e", alpha=0.85, edgecolor="black")
    ax2.set_ylabel("RMSE (mV)", color="#ff7f0e")
    ax2.tick_params(axis='y', labelcolor="#ff7f0e")

    plt.title("Ablation Study: Progressive Accuracy Across Framework Stages (Held-Out Test Data)")
    fig.tight_layout()
    plt.savefig(os.path.join(CALIBRATION_DIR, "ablation_comparison.png"), dpi=200)
    plt.close()

    # Figure 2: Waveforms overlay
    plt.figure(figsize=(14, 6))
    x_axis = np.arange(ACTIVE_START, ACTIVE_END)
    plt.plot(x_axis, target, label="Measured Physical Ground Truth", color="black", linewidth=1.2, alpha=0.9)
    plt.plot(x_axis, wf_A[ACTIVE_START:ACTIVE_END], label=f"Model A: HW-Only (r={results[0]['pearson_r']:+.3f})", color="#aec7e8", linestyle=":", linewidth=0.9)
    plt.plot(x_axis, wf_B[ACTIVE_START:ACTIVE_END], label=f"Model B: +Opcode (r={results[1]['pearson_r']:+.3f})", color="#1f77b4", linestyle="--", linewidth=0.9)
    plt.plot(x_axis, wf_C[ACTIVE_START:ACTIVE_END], label=f"Model C: +Dynamics (r={results[2]['pearson_r']:+.3f})", color="#ff7f0e", linestyle="-.", linewidth=0.9)
    plt.plot(x_axis, wf_D[ACTIVE_START:ACTIVE_END], label=f"Model D: +RLC Channel (r={results[3]['pearson_r']:+.3f})", color="#2ca02c", linestyle="-", linewidth=1.3)

    plt.title("Waveform Reconstruction Across Ablation Hierarchy vs Physical Power Measurement")
    plt.xlabel("Sample Index")
    plt.ylabel("Voltage (V)")
    plt.legend(loc="upper right", framealpha=0.9)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(CALIBRATION_DIR, "ablation_waveforms.png"), dpi=200)
    plt.close()

    print(f"\n[DONE] 11_ablation_study.py finished successfully.")

if __name__ == "__main__":
    main()

