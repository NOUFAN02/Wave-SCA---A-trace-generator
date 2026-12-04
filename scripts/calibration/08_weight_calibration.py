#!/usr/bin/env python3
"""
08_weight_calibration.py — Ordinary Least Squares Weight Calibration

Calibrates the 8 full-rank parameters (FEATURE_NAMES) of the InstructionAwareLeakageModel:
  - Baseline quiescent leakage
  - Opcode-specific offsets (Load, Store, ALU)
  - Microarchitectural state transitions (Register HD, Memory Bus HW, Memory Bus HD, Memory Addr HD)
  - Switching interaction term (Mem Data HW x Reg HD)

Uses empirical physical power traces from the training split (60% of 10,000 traces).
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

from framework.calibration.calibration_utils import (
    load_traces, load_plaintexts, split_indices, build_execution_log,
    build_feature_matrix, get_instruction_sample_positions, extract_measured_at_positions,
    ensure_dirs, save_json, CALIBRATION_DIR, RECOVERED_KEY, FEATURE_NAMES
)

# Full-rank 8-feature design (ALU is the reference opcode folded into the baseline)
WEIGHT_NAMES = list(FEATURE_NAMES)

def main():
    ensure_dirs()
    print("=" * 70)
    print("  08  Instruction-Aware Leakage Weight Calibration (OLS)")
    print("=" * 70)

    # 1. Load dataset & plaintexts
    print("\n[1/6] Loading physical trace set and plaintext records...")
    traces = load_traces()
    plaintexts = load_plaintexts()
    total_traces = traces.shape[0]
    print(f"  Traces on disk: {traces.shape} | Plaintexts: {plaintexts.shape}")

    # 2. Deterministic Train/Test Split (60% Train, 40% Test)
    print("\n[2/6] Partitioning dataset into 60/40 Train/Test split...")
    train_idx, test_idx = split_indices(total=total_traces, train_frac=0.6, seed=2024)
    print(f"  Training partition: {len(train_idx)} traces | Test partition: {len(test_idx)} traces")

    # 3. Build Instruction Features & Extract Physical Power
    N_EMULATED = 250  # representative sample of training traces
    print(f"\n[3/6] Simulating Cortex-M0 microarchitecture for {N_EMULATED} training traces...")
    t0 = time.time()
    
    X_list = []
    y_list = []
    
    for i in range(N_EMULATED):
        trace_idx = train_idx[i]
        pt = plaintexts[trace_idx]
        tr = traces[trace_idx]
        
        log = build_execution_log(pt, RECOVERED_KEY)
        F = build_feature_matrix(log)  # (n_events, len(FEATURE_NAMES))
        pos = get_instruction_sample_positions(log, start_offset=2100, samples_per_cycle=31.0)
        y = extract_measured_at_positions(tr, pos, window_half=5)  # (113,)
        
        X_list.append(F)
        y_list.append(y)
        
        if (i + 1) % 50 == 0 or (i + 1) == N_EMULATED:
            print(f"  Processed {i + 1}/{N_EMULATED} traces in {time.time() - t0:.1f}s")
            
    X_train = np.vstack(X_list)          # (N_EMULATED * n_events, len(FEATURE_NAMES))
    y_train = np.concatenate(y_list)     # (N_EMULATED * 113,)
    print(f"  Constructed Design Matrix X: {X_train.shape} | Observation Vector y: {y_train.shape}")

    # 4. Ordinary Least Squares (OLS) Regression
    print("\n[4/6] Executing Ordinary Least Squares parameter estimation...")
    w_raw, residuals, rank, s = np.linalg.lstsq(X_train, y_train, rcond=None)
    
    # Goodness-of-fit on training features
    y_pred = X_train @ w_raw
    ss_tot = np.sum((y_train - np.mean(y_train)) ** 2)
    ss_res = np.sum((y_train - y_pred) ** 2)
    r2_train = float(1.0 - (ss_res / (ss_tot + 1e-15)))
    r_train = float(np.corrcoef(y_train, y_pred)[0, 1])
    rmse_train = float(np.sqrt(np.mean((y_train - y_pred) ** 2)))

    print(f"  Rank of X: {rank}/{X_train.shape[1]}")
    print(f"  Singular values: {s}")
    print(f"  Training Fit Metrics:")
    print(f"    - Pearson Correlation r : {r_train:+.4f}")
    print(f"    - Coefficient of Det R² : {r2_train:.4f}")
    print(f"    - RMSE                  : {rmse_train:.6f} V")

    # Format weights dictionary (both raw in Volts and scaled for model)
    raw_weights_dict = {name: float(w_raw[i]) for i, name in enumerate(WEIGHT_NAMES)}
    
    # Scale-normalized weights (baseline = 1.0, preserving relative dynamic ratios)
    base_val = abs(raw_weights_dict[WEIGHT_NAMES[0]]) if abs(raw_weights_dict[WEIGHT_NAMES[0]]) > 1e-12 else 1e-3
    norm_weights_dict = {name: float(raw_weights_dict[name] / base_val) for name in WEIGHT_NAMES}
    norm_weights_dict[WEIGHT_NAMES[0]] = 1.0

    print("\n  Calibrated Parameters (Physical Units V vs Normalized Relative):")
    for name in WEIGHT_NAMES:
        print(f"    {name:<15}: {raw_weights_dict[name]:+12.6e} V  |  relative: {norm_weights_dict[name]:+8.4f}")

    # 5. Export JSON Results
    print("\n[5/6] Exporting calibrated weight artifacts...")
    result_data = {
        "status": "calibrated",
        "method": "Ordinary Least Squares (OLS) on physical Cortex-M0 power traces",
        "n_training_traces_total": len(train_idx),
        "n_training_traces_profiled": N_EMULATED,
        "n_instruction_events_fitted": len(y_train),
        "weights": raw_weights_dict,
        "normalized_weights": norm_weights_dict,
        "weight_vector": [float(w) for w in w_raw],
        "training_metrics": {
            "pearson_r": r_train,
            "r_squared": r2_train,
            "rmse_volts": rmse_train
        },
        "condition_number": float(s[0] / s[-1]) if s[-1] > 0 else None
    }
    
    out_json = os.path.join(CALIBRATION_DIR, "calibrated_weights.json")
    save_json(result_data, out_json)
    

    # 6. Generate Publication Figures
    print("\n[6/6] Generating calibration visualization plots...")
    
    # Figure A: Bar plot of calibrated weights
    plt.figure(figsize=(10, 5))
    x_pos = np.arange(len(WEIGHT_NAMES))
    vals = [raw_weights_dict[k] for k in WEIGHT_NAMES]
    colors = ["#1f77b4" if v >= 0 else "#d62728" for v in vals]
    plt.bar(x_pos, vals, color=colors, alpha=0.85, edgecolor="black")
    plt.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    plt.xticks(x_pos, WEIGHT_NAMES, rotation=30, ha="right", fontsize=10)
    plt.ylabel("Calibrated Weight Coefficient (V)")
    plt.title("ARM Cortex-M0 Instruction-Aware Leakage Model: Calibrated Weights (OLS)")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(CALIBRATION_DIR, "calibrated_weights_bar.png"), dpi=200)
    plt.close()

    print(f"\n[DONE] 08_weight_calibration.py finished successfully in {time.time() - t0:.1f}s.")

if __name__ == "__main__":
    main()

