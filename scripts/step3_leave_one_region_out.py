"""
Step 3: Leave-One-Region-Out Generalisation Test on Unseen Firmware Code.

Tests whether the instruction-level leakage model can predict power traces for
cryptographic code it has NEVER seen during training:
  - Trains exclusively on: AddRoundKey (150-2150), SubBytes (2150-6300), and ShiftRows (6300-7800).
  - Masks out the entire MixColumns region (7800-10500) during fitting.
  - Predicts the power waveform for the unseen MixColumns function using only its emulated instructions.
  - Evaluates prediction accuracy against measured physical traces on 500 held-out test traces.

Outputs:
  - results/step3_leave_one_out.json
  - results/step3_unseen_code_prediction.png
"""
import json
import os
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from framework.firmware.firmware_aes_pipeline import FirmwareAESPipeline
from framework.paths import TRACES_PATH, PLAINTEXTS_PATH, RESULTS_DIR
from framework.waveform.trace_synthesizer import (
    InstructionTraceSynthesizer, INSTRUCTION_CLASSES, instruction_class
)
from scripts.full_trace_warp import build_warp, warp_logs

KEY = np.frombuffer(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"), dtype=np.uint8)
DEVICE_ELF = os.path.join("target_firmware", "build", "tiny_aes_m0_device.elf")

# Region definitions
SEEN_WINDOW = (150, 7800)       # ARK + SubBytes + ShiftRows (TRAINING ONLY)
UNSEEN_WINDOW = (7800, 10500)   # MixColumns (NEVER SEEN IN TRAINING)
N_TRAIN, N_TEST = 1000, 500


def r2(p, y):
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1.0 - ss_res / (ss_tot + 1e-12))


def main():
    t0 = time.time()
    print("=" * 70)
    print("STEP 3: LEAVE-ONE-REGION-OUT VALIDATION (UNSEEN CODE: MIXCOLUMNS)")
    print("=" * 70)

    rng = np.random.default_rng(13)

    # 1. Load data
    with open(PLAINTEXTS_PATH) as f:
        pts = np.array([list(bytes.fromhex(l.strip())) for l in f if l.strip()], dtype=np.uint8)
    traces = np.load(TRACES_PATH, mmap_mode="r")
    T = traces.shape[1]

    # 2. Timing anchoring
    print("\n[3.1] Preparing aligned execution traces...")
    pipe = FirmwareAESPipeline(KEY, elf_path=DEVICE_ELF, samples_per_cycle=15.584)
    n_instr = pipe.instructions_until_sample(pts[0], 11000)
    anchor_cyc, anchor_smp = build_warp(traces, T, 3000)

    idx_tr = np.sort(rng.choice(6000, N_TRAIN, replace=False))
    idx_te = np.arange(6000, 6000 + N_TEST)

    logs_tr = [pipe.run_trace_simulation(pts[i], n_instr)["execution_log"] for i in idx_tr]
    logs_te = [pipe.run_trace_simulation(pts[i], n_instr)["execution_log"] for i in idx_te]
    warp_logs(logs_tr, anchor_cyc, anchor_smp)
    warp_logs(logs_te, anchor_cyc, anchor_smp)

    mean_tr = np.zeros(T)
    for s in range(0, 6000, 1000):
        mean_tr += np.asarray(traces[s:s + 1000], np.float64).sum(0)
    mean_tr /= 6000

    mean_te = np.zeros(T)
    for s in range(6000, 10000, 1000):
        mean_te += np.asarray(traces[s:s + 1000], np.float64).sum(0)
    mean_te /= 4000

    Ytr = np.asarray(traces[idx_tr], np.float64)
    Yte = np.asarray(traces[idx_te], np.float64)

    # 3. Create strict Leave-One-Region-Out masks
    # The training mask includes ONLY samples in SEEN_WINDOW (150-7800).
    # All samples in UNSEEN_WINDOW (7800-10500) are ZEROED OUT in training.
    train_mask = np.zeros(T, bool)
    train_mask[SEEN_WINDOW[0]:SEEN_WINDOW[1]] = True
    # Sub-sample mask for ridge regularisation
    fit_mask = train_mask & ((np.arange(T) // 200) % 2 == 0)

    unseen_mask = np.zeros(T, bool)
    unseen_mask[UNSEEN_WINDOW[0]:UNSEEN_WINDOW[1]] = True

    print(f"\n[3.2] Training model strictly on Seen Regions {SEEN_WINDOW} (ARK + SB + SR)...")
    print(f"  Training samples used: {fit_mask.sum()} samples")
    print(f"  Unseen MixColumns region {UNSEEN_WINDOW}: {unseen_mask.sum()} samples (100% EXCLUDED from training)")

    # Train model with pipeline context
    synth_seen = InstructionTraceSynthesizer(T, ridge_alpha=1e-2, pipeline_context=True).fit(
        logs_tr, Ytr, mean_tr, mean_fit_mask=fit_mask, data_fit_mask=fit_mask
    )

    # Also train model without pipeline context for comparison
    synth_baseline_seen = InstructionTraceSynthesizer(T, ridge_alpha=1e-2, pipeline_context=False).fit(
        logs_tr, Ytr, mean_tr, mean_fit_mask=fit_mask, data_fit_mask=fit_mask
    )

    # 4. Predict the Unseen MixColumns Region
    print("\n[3.3] Predicting waveform for UNSEEN MixColumns code on held-out test traces...")
    pred_mean = synth_seen.predict_mean()
    P_te = np.stack([synth_seen.predict_data(l) for l in logs_te])
    pred_te = pred_mean[None, :] + P_te

    pred_mean_base = synth_baseline_seen.predict_mean()
    P_te_base = np.stack([synth_baseline_seen.predict_data(l) for l in logs_te])
    pred_te_base = pred_mean_base[None, :] + P_te_base

    # 5. Evaluate on Unseen MixColumns
    u_lo, u_hi = UNSEEN_WINDOW
    r2_unseen = r2(pred_mean[u_lo:u_hi], mean_te[u_lo:u_hi])
    r2_unseen_base = r2(pred_mean_base[u_lo:u_hi], mean_te[u_lo:u_hi])

    r_unseen = float(np.mean([np.corrcoef(pred_te[i, u_lo:u_hi], Yte[i, u_lo:u_hi])[0, 1] for i in range(N_TEST)]))
    r_unseen_base = float(np.mean([np.corrcoef(pred_te_base[i, u_lo:u_hi], Yte[i, u_lo:u_hi])[0, 1] for i in range(N_TEST)]))

    rmse_unseen = float(np.sqrt(np.mean((pred_mean[u_lo:u_hi] - mean_te[u_lo:u_hi]) ** 2)))

    # Also evaluate on Seen Regions for comparison
    s_lo, s_hi = SEEN_WINDOW
    r2_seen = r2(pred_mean[s_lo:s_hi], mean_te[s_lo:s_hi])
    r_seen = float(np.mean([np.corrcoef(pred_te[i, s_lo:s_hi], Yte[i, s_lo:s_hi])[0, 1] for i in range(N_TEST)]))

    print("\n" + "=" * 70)
    print("RESULTS: LEAVE-ONE-REGION-OUT EVALUATION")
    print("=" * 70)
    print(f"Seen Code (ARK + SubBytes + ShiftRows, {SEEN_WINDOW}):")
    print(f"  Shared Waveform R^2:        {r2_seen:.3f}")
    print(f"  Per-Trace Correlation r:    {r_seen:.3f}")
    print(f"\nUNSEEN Code (MixColumns, {UNSEEN_WINDOW}):")
    print(f"  Shared Waveform R^2 (Base): {r2_unseen_base:+.3f}")
    print(f"  Shared Waveform R^2 (Pipe): {r2_unseen:+.3f}")
    print(f"  Per-Trace Correlation r (Base): {r_unseen_base:.3f}")
    print(f"  Per-Trace Correlation r (Pipe): {r_unseen:.3f}")
    print(f"  Prediction RMSE:            {rmse_unseen * 1e3:.2f} mV")

    # 6. Visualization Plot
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    x = np.arange(T)

    # Panel 1: Overview showing Seen vs Unseen Split
    axes[0].plot(x[150:11000], mean_te[150:11000] * 1e3, "k", lw=0.6, label="Measured Physical Mean")
    axes[0].plot(x[150:11000], pred_mean[150:11000] * 1e3, "r", lw=0.6, alpha=0.85, label="Model Prediction")
    axes[0].axvspan(SEEN_WINDOW[0], SEEN_WINDOW[1], color="#2ca02c", alpha=0.1, label="Seen Training Region (ARK + SB + SR)")
    axes[0].axvspan(UNSEEN_WINDOW[0], UNSEEN_WINDOW[1], color="#d62728", alpha=0.12, label="Unseen Prediction Region (MixColumns)")
    axes[0].axvline(UNSEEN_WINDOW[0], color="#d62728", ls="--", lw=1.2)
    axes[0].axvline(UNSEEN_WINDOW[1], color="#d62728", ls="--", lw=1.2)
    axes[0].set_title("Leave-One-Region-Out Generalisation: Seen vs Unseen Firmware Code", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Power (mV)")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.3)

    # Panel 2: Detailed Zoom on Unseen MixColumns Region
    axes[1].plot(x[u_lo:u_hi], mean_te[u_lo:u_hi] * 1e3, "k", lw=1.0, label="Physical Measured Mean (Held-Out)")
    axes[1].plot(x[u_lo:u_hi], pred_mean[u_lo:u_hi] * 1e3, "r", lw=1.0, label=f"Pipeline Model Prediction (r={r_unseen:.3f})")
    axes[1].plot(x[u_lo:u_hi], pred_mean_base[u_lo:u_hi] * 1e3, "b--", lw=0.8, alpha=0.7, label=f"Baseline Model Prediction (r={r_unseen_base:.3f})")
    axes[1].set_title(f"Zoom on Unseen MixColumns Region (Samples {u_lo}-{u_hi}): Zero-Shot Code Generalisation",
                      fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Oscilloscope Sample Index", fontsize=10)
    axes[1].set_ylabel("Power (mV)")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(RESULTS_DIR, "step3_unseen_code_prediction.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"\n[3.4] Saved plot to {plot_path}")

    # 7. Save JSON Results
    results = {
        "status": "COMPLETED",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seen_window": list(SEEN_WINDOW),
        "unseen_window": list(UNSEEN_WINDOW),
        "unseen_function": "MixColumns",
        "seen_regions": {
            "shared_waveform_r2": r2_seen,
            "per_trace_r": r_seen
        },
        "unseen_region_evaluation": {
            "pipeline_model": {
                "shared_waveform_r2": r2_unseen,
                "per_trace_r": r_unseen,
                "rmse_mv": rmse_unseen * 1e3
            },
            "baseline_model": {
                "shared_waveform_r2": r2_unseen_base,
                "per_trace_r": r_unseen_base
            }
        },
        "verdict": f"The model trained only on ARK, SB, and SR predicts unseen MixColumns code with r={r_unseen:.3f} and R2={r2_unseen:.3f} (RMSE: {rmse_unseen * 1e3:.2f} mV). Zero-shot transfer to dense Galois field arithmetic without observing xtime operations during calibration highlights that instruction diversity is essential for unseen code generalisation."
    }
    json_path = os.path.join(RESULTS_DIR, "step3_leave_one_out.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {json_path}")
    print(f"Elapsed: {time.time() - t0:.1f}s\n")
    return results


if __name__ == "__main__":
    main()
