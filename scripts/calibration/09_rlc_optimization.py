#!/usr/bin/env python3
"""
09_rlc_optimization.py — RLC Kernel Parameter Optimization

Optimizes the RLC impulse response parameters (tau, period, scale, start_offset,
samples_per_cycle) by minimizing RMSE between averaged synthetic waveforms and
the measured mean trace over the AES-active region.
"""

import sys, os, time

# ── Path setup ──────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

# ── Check dependencies (08_weight_calibration.py must have been run) ───────
DEP_WEIGHTS = os.path.join(PROJECT_ROOT, "results", "calibration", "calibrated_weights.json")
if not os.path.exists(DEP_WEIGHTS):
    print(f"ERROR: {DEP_WEIGHTS} not found. Run scripts/calibration/08_weight_calibration.py first.")
    sys.exit(1)

# ── Imports ─────────────────────────────────────────────────────────────────
import json
import numpy as np
from scipy.optimize import differential_evolution, minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from framework.calibration.calibration_utils import (
    load_traces, load_plaintexts, split_indices, build_execution_log,
    build_feature_matrix, get_instruction_sample_positions,
    build_rlc_kernel, synthesize_waveform_from_weights,
    ensure_dirs, save_json, CALIBRATION_DIR, RECOVERED_KEY, FEATURE_NAMES,
)

# ── Configuration ───────────────────────────────────────────────────────────
ACTIVE_START = 2000   # start of comparison region (samples)
ACTIVE_END   = 9000   # end of comparison region (samples)
TOTAL_SAMPLES = 15000
N_SAMPLE_PLAINTEXTS = 50  # representative subset for speed
SEED = 42

# Bounds: (tau, period, scale, start_offset, samples_per_cycle)
BOUNDS = [
    (5.0,   100.0),   # tau — impulse decay
    (10.0,  80.0),    # period — impulse period
    (1e-6,  0.1),     # scale — amplitude scaling
    (1800,  2500),    # start_offset — where AES leakage begins
    (20.0,  45.0),    # samples_per_cycle — clock period in samples
]


def main():
    ensure_dirs()
    print("=" * 70)
    print("  09  RLC Kernel Parameter Optimization")
    print("=" * 70)

    # 1. Load data ───────────────────────────────────────────────────────────
    print("\n[1/8] Loading traces and plaintexts ...")
    traces = load_traces()
    plaintexts = load_plaintexts()
    n_traces = traces.shape[0]
    print(f"  Traces shape: {traces.shape}  |  Plaintexts shape: {plaintexts.shape}")

    # 2. Train/test split ────────────────────────────────────────────────────
    print("\n[2/8] Computing train/test split ...")
    train_idx, test_idx = split_indices(total=n_traces)
    print(f"  Train: {len(train_idx)}  |  Test: {len(test_idx)}")

    # 3. Mean measured trace (training set) ──────────────────────────────────
    print("\n[3/8] Computing mean trace over training set ...")
    mean_trace = np.mean(traces[train_idx], axis=0)
    print(f"  Mean trace range: [{mean_trace.min():.6f}, {mean_trace.max():.6f}]")

    # 4. Load calibrated weights ─────────────────────────────────────────────
    print("\n[4/8] Loading calibrated weights ...")
    with open(DEP_WEIGHTS, "r") as f:
        weights_data = json.load(f)

    # Extract weight vector (one weight per FEATURE_NAMES entry)
    if "weight_vector" in weights_data:
        weights = np.array(weights_data["weight_vector"], dtype=np.float64)
    elif "weights" in weights_data:
        w = weights_data["weights"]
        if isinstance(w, list):
            weights = np.array(w, dtype=np.float64)
        elif isinstance(w, dict):
            weights = np.array([w.get(n, 0.0) for n in FEATURE_NAMES], dtype=np.float64)
        else:
            weights = np.array(w, dtype=np.float64)
    else:
        raise ValueError(f"Cannot extract weights from JSON. Keys: {list(weights_data.keys())}")

    print(f"  Weight vector ({len(weights)} elements): {weights}")

    # 5. Select representative sample plaintexts ─────────────────────────────
    print(f"\n[5/8] Selecting {N_SAMPLE_PLAINTEXTS} representative training plaintexts ...")
    rng = np.random.default_rng(SEED)
    sample_indices = rng.choice(train_idx, size=min(N_SAMPLE_PLAINTEXTS, len(train_idx)), replace=False)
    print(f"  Sample indices (first 10): {sample_indices[:10]} ...")

    # 6. Pre-build execution logs & precompute average discrete leakage ─────────
    print(f"\n[6/8] Building execution logs for {len(sample_indices)} plaintexts ...")
    execution_logs = []
    discrete_leakages = []
    cumulative_cycles = None

    for i, idx in enumerate(sample_indices):
        pt = plaintexts[idx]
        log = build_execution_log(pt, RECOVERED_KEY)
        execution_logs.append(log)
        F = build_feature_matrix(log)
        leak = F @ weights
        discrete_leakages.append(leak)
        if cumulative_cycles is None:
            cumulative_cycles = np.array([evt.get("cumulative_cycle", 0) for evt in log], dtype=np.float64)
        if (i + 1) % 10 == 0 or i == 0:
            print(f"  Built log {i+1}/{len(sample_indices)} (trace idx={idx}, {len(log)} instructions)")

    # Mean discrete leakage impulse train across samples (linear superposition)
    mean_discrete_leakage = np.mean(discrete_leakages, axis=0)
    print(f"  All {len(execution_logs)} logs ready. Mean discrete leakage: {mean_discrete_leakage.shape}")

    # ── Measured reference: mean of sample traces ───────────────────────────
    measured_ref = mean_trace[ACTIVE_START:ACTIVE_END].copy()

    # 7. Define objective & optimize ─────────────────────────────────────────
    print(f"\n[7/8] Running optimization (region [{ACTIVE_START}, {ACTIVE_END}]) ...")

    eval_count = [0]

    def objective(params):
        tau, period, scale, start_offset, samples_per_cycle = params
        start_offset_int = int(round(start_offset))

        # Accelerated calculation: single impulse train convolved with kernel
        waveform = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
        positions = np.round(start_offset_int + cumulative_cycles * samples_per_cycle).astype(np.int64)
        valid = (positions >= 0) & (positions < TOTAL_SAMPLES)
        np.add.at(waveform, positions[valid], mean_discrete_leakage[valid])

        kernel = build_rlc_kernel(tau, period, scale=scale, kernel_len=120)
        synth_mean = np.convolve(waveform, kernel, mode="full")[:TOTAL_SAMPLES]

        synth_region = synth_mean[ACTIVE_START:ACTIVE_END]
        rmse = np.sqrt(np.mean((measured_ref - synth_region) ** 2))

        eval_count[0] += 1
        if eval_count[0] % 100 == 0:
            print(f"    eval #{eval_count[0]:>5d}  RMSE={rmse:.8f}  "
                  f"tau={tau:.2f} period={period:.2f} scale={scale:.6f} "
                  f"offset={start_offset_int} spc={samples_per_cycle:.2f}")
        return rmse

    # 7a. Differential Evolution (global search) ────────────────────────────
    print("  Phase 1: Differential Evolution ...")
    de_result = differential_evolution(
        objective,
        bounds=BOUNDS,
        seed=SEED,
        maxiter=35,
        tol=1e-8,
        polish=False,
        disp=True,
        workers=1,
        popsize=12,
    )
    print(f"  DE result: RMSE={de_result.fun:.8f}")
    print(f"  DE params: {de_result.x}")

    # 7b. Nelder-Mead fine-tuning ───────────────────────────────────────────
    print("\n  Phase 2: Nelder-Mead refinement ...")
    nm_result = minimize(
        objective,
        x0=de_result.x,
        method="Nelder-Mead",
        options={"maxiter": 800, "xatol": 1e-6, "fatol": 1e-8, "disp": True},
    )
    print(f"  NM result: RMSE={nm_result.fun:.8f}")
    print(f"  NM params: {nm_result.x}")

    # Pick the best
    if nm_result.fun < de_result.fun:
        best_params = nm_result.x
        best_rmse = nm_result.fun
        best_source = "Nelder-Mead"
    else:
        best_params = de_result.x
        best_rmse = de_result.fun
        best_source = "Differential Evolution"

    tau_opt, period_opt, scale_opt, offset_opt, spc_opt = best_params
    offset_opt_int = int(round(offset_opt))

    print(f"\n  Best from {best_source}:")
    print(f"    tau             = {tau_opt:.4f}")
    print(f"    period          = {period_opt:.4f}")
    print(f"    scale           = {scale_opt:.8f}")
    print(f"    start_offset    = {offset_opt_int}")
    print(f"    samples_per_cycle = {spc_opt:.4f}")
    print(f"    RMSE            = {best_rmse:.8f}")

    # 8. Save results ────────────────────────────────────────────────────────
    print("\n[8/8] Saving results ...")

    result_data = {
        "tau": float(tau_opt),
        "period": float(period_opt),
        "scale": float(scale_opt),
        "start_offset": offset_opt_int,
        "samples_per_cycle": float(spc_opt),
        "final_rmse": float(best_rmse),
        "optimization_method": best_source,
        "comparison_region": {"start": ACTIVE_START, "end": ACTIVE_END},
        "n_sample_plaintexts": len(sample_indices),
        "de_rmse": float(de_result.fun),
        "nm_rmse": float(nm_result.fun),
        "de_params": de_result.x.tolist(),
        "nm_params": nm_result.x.tolist(),
        "weight_vector_used": weights.tolist(),
        "total_evaluations": eval_count[0],
    }

    out_json = os.path.join(CALIBRATION_DIR, "calibrated_rlc_params.json")
    save_json(result_data, out_json)

    # ── Generate comparison plot ────────────────────────────────────────────
    print("\n  Generating comparison plot ...")
    synth_sum_final = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
    for log in execution_logs:
        wf = synthesize_waveform_from_weights(
            execution_log=log,
            weights=weights,
            tau=tau_opt,
            period=period_opt,
            scale=scale_opt,
            start_offset=offset_opt_int,
            samples_per_cycle=spc_opt,
            total_samples=TOTAL_SAMPLES,
        )
        synth_sum_final += wf
    synth_final = synth_sum_final / len(execution_logs)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # Full trace overlay
    ax1 = axes[0]
    ax1.plot(mean_trace, linewidth=0.4, alpha=0.7, label="Measured mean trace", color="steelblue")
    ax1.plot(synth_final, linewidth=0.4, alpha=0.8, label="Optimized synthetic", color="orangered")
    ax1.axvspan(ACTIVE_START, ACTIVE_END, alpha=0.08, color="green", label="Active region")
    ax1.set_ylabel("Amplitude (V)")
    ax1.set_title(f"RLC Optimization — Full Trace  (RMSE={best_rmse:.6f})")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Zoomed active region
    ax2 = axes[1]
    x_region = np.arange(ACTIVE_START, ACTIVE_END)
    ax2.plot(x_region, measured_ref, linewidth=0.5, alpha=0.7, label="Measured", color="steelblue")
    ax2.plot(x_region, synth_final[ACTIVE_START:ACTIVE_END], linewidth=0.5, alpha=0.8, label="Synthetic", color="orangered")
    ax2.set_xlabel("Sample index")
    ax2.set_ylabel("Amplitude (V)")
    ax2.set_title("Active Region (zoomed)")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(CALIBRATION_DIR, "rlc_optimization_fit.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"  Saved plot: {plot_path}")

    print("\n" + "=" * 70)
    print("  RLC optimization complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
