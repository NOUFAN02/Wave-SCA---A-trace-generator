"""
NOTE (2026-11-22): timing here is warped onto measured CPA anchors, so its R^2 values are not predictions of timing. Current approach (no warp): scripts/timing/full_trace_model_v2.py.

Step 2: Full-Round Device Profile Training with Pipeline Context.

Trains the instruction-level leakage model across the entire 15,000-sample window
(covering AddRoundKey, SubBytes, ShiftRows, MixColumns, and start of Round 2).
Incorporates pipeline context (previous and next instruction class + opcode transitions),
validates on 500 held-out traces, and performs an ablation comparing with/without pipeline context.

Outputs:
  - profiles/cortex_m0_full_round.npz
  - results/step2_full_round_model.json
  - results/step2_full_round_match.png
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

from framework.firmware.firmware_aes_pipeline import FirmwareAESPipeline, MEASURED_SBOX_PEAKS
from framework.models.aes import SBOX, HW_LUT
from framework.models.leakage_models import SBoxOutputHW
from framework.cpa.cpa_engine import CPAEngine
from framework.paths import TRACES_PATH, PLAINTEXTS_PATH, RESULTS_DIR, PROFILES_DIR
from framework.waveform.device_profile import DeviceProfile
from framework.waveform.trace_synthesizer import (
    InstructionTraceSynthesizer, INSTRUCTION_CLASSES, instruction_class
)
from scripts.full_trace_warp import build_warp, warp_logs

KEY = np.frombuffer(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"), dtype=np.uint8)
DEVICE_ELF = os.path.join("target_firmware", "build", "tiny_aes_m0_device.elf")
FULL_WINDOW = (150, 14850)
N_TRAIN, N_TEST = 1000, 500
REGIONS = {
    "AddRoundKey (150-2150)": (150, 2150),
    "SubBytes (2150-6300)": (2150, 6300),
    "ShiftRows/MixColumns (6300-10500)": (6300, 10500),
    "Round 2 Start (10500-14850)": (10500, 14850)
}


class ArrayCPA(CPAEngine):
    def __init__(self, arr):
        self._traces_mmap = arr
        self.traces_path = "mem"


def r2(p, y):
    return float(1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def evaluate_model(synth, logs_te, Yte, mean_te, hold, lo, hi):
    pm = synth.predict_mean()
    P = np.stack([synth.predict_data(l) for l in logs_te])
    synth_te = pm[None, :] + P

    # 1. Shared waveform R^2 and per-trace r
    full_r2 = r2(pm[hold], mean_te[hold])
    per_trace_r = float(np.mean([np.corrcoef(synth_te[i, lo:hi], Yte[i, lo:hi])[0, 1] for i in range(len(Yte))]))

    region_stats = {}
    for name, (a, b) in REGIONS.items():
        m = hold.copy()
        m[:a] = False
        m[b:] = False
        rr = r2(pm[m], mean_te[m]) if m.sum() else float("nan")
        pr = float(np.mean([np.corrcoef(synth_te[i, a:b], Yte[i, a:b])[0, 1] for i in range(len(Yte))]))
        region_stats[name] = {"r2": rr, "per_trace_r": pr}

    # 2. S-box data leakage correlation
    mean_tr = pm  # reference mean
    Pc = P - P.mean(0)
    Rc = (Yte - mean_tr) - (Yte - mean_tr).mean(0)
    col = (Pc * Rc).sum(0) / np.sqrt((Pc ** 2).sum(0) * (Rc ** 2).sum(0) + 1e-30)
    rho_sbox = [float(col[p]) for p in MEASURED_SBOX_PEAKS]

    # 3. CPA on synthetic traces
    rng = np.random.default_rng(42)
    noisy = synth_te + rng.normal(0, synth.noise_std, synth_te.shape)
    cpa = ArrayCPA(noisy[:, lo:hi].astype(np.float32))
    model = SBoxOutputHW()
    with open(PLAINTEXTS_PATH) as f:
        pts = np.array([list(bytes.fromhex(l.strip())) for l in f if l.strip()], dtype=np.uint8)
    idx_te = np.arange(6000, 6000 + len(Yte))
    rec = [cpa.run_cpa(pts[idx_te], bb, model, sample_range=(0, hi - lo)) for bb in range(16)]
    nbytes = sum(int(r["best_guess"]) == int(KEY[bb]) for bb, r in enumerate(rec))

    return {
        "full_window_r2": full_r2,
        "full_window_r": per_trace_r,
        "regions": region_stats,
        "rho_sbox_median": float(np.median(rho_sbox)),
        "cpa_bytes_recovered": int(nbytes),
        "synth_mean": pm,
        "synth_te": synth_te
    }


def main():
    t0 = time.time()
    print("=" * 70)
    print("STEP 2: FULL-ROUND TRAINING WITH PIPELINE CONTEXT (HELD-OUT VALIDATION)")
    print("=" * 70)

    rng = np.random.default_rng(7)
    lo, hi = FULL_WINDOW

    # 1. Load data
    with open(PLAINTEXTS_PATH) as f:
        pts = np.array([list(bytes.fromhex(l.strip())) for l in f if l.strip()], dtype=np.uint8)
    traces = np.load(TRACES_PATH, mmap_mode="r")
    T = traces.shape[1]

    # 2. Timing anchoring across full round
    print("\n[2.1] Anchoring timing across full 15k window from CPA landmarks...")
    pipe = FirmwareAESPipeline(KEY, elf_path=DEVICE_ELF, samples_per_cycle=15.584)
    n_instr = pipe.instructions_until_sample(pts[0], hi + 400)
    anchor_cyc, anchor_smp = build_warp(traces, T, 3000)
    print(f"  Anchored with {len(anchor_cyc)} landmarks covering cycles {anchor_cyc[0]:.0f}-{anchor_cyc[-1]:.0f}")

    # 3. Emulate train and test sets
    print(f"\n[2.2] Emulating {N_TRAIN} training and {N_TEST} held-out test traces ({n_instr} instructions each)...")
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

    window = np.zeros(T, bool)
    window[lo:hi] = True
    fit_mask = window & ((np.arange(T) // 500) % 2 == 0)
    hold = window & ~fit_mask

    # 4. Train Model A: Without Pipeline Context (Baseline)
    print("\n[2.3] Training Model A: Standard Instruction Features (No Pipeline Context)...")
    synth_baseline = InstructionTraceSynthesizer(T, ridge_alpha=1e-2, pipeline_context=False).fit(
        logs_tr, Ytr, mean_tr, mean_fit_mask=fit_mask, data_fit_mask=fit_mask
    )
    eval_baseline = evaluate_model(synth_baseline, logs_te, Yte, mean_te, hold, lo, hi)
    print(f"  Model A -> Full R2: {eval_baseline['full_window_r2']:.3f}, Per-Trace r: {eval_baseline['full_window_r']:.3f}, "
          f"CPA: {eval_baseline['cpa_bytes_recovered']}/16")

    # 5. Train Model B: With Pipeline Context (ABBY-style)
    print("\n[2.4] Training Model B: With Full Pipeline Context (Current + Prev + Next + Opcode HD)...")
    synth_pipeline = InstructionTraceSynthesizer(T, ridge_alpha=1e-2, pipeline_context=True).fit(
        logs_tr, Ytr, mean_tr, mean_fit_mask=fit_mask, data_fit_mask=fit_mask
    )
    eval_pipeline = evaluate_model(synth_pipeline, logs_te, Yte, mean_te, hold, lo, hi)
    print(f"  Model B -> Full R2: {eval_pipeline['full_window_r2']:.3f}, Per-Trace r: {eval_pipeline['full_window_r']:.3f}, "
          f"CPA: {eval_pipeline['cpa_bytes_recovered']}/16")

    print("\n=== ABLATION: IMPACT OF PIPELINE CONTEXT ACROSS REGIONS ===")
    print(f"{'Region':<36}{'Baseline R2':>13}{'Pipeline R2':>13}{'Baseline r':>12}{'Pipeline r':>12}")
    print("-" * 86)
    for name in REGIONS:
        b_r2 = eval_baseline["regions"][name]["r2"]
        p_r2 = eval_pipeline["regions"][name]["r2"]
        b_r = eval_baseline["regions"][name]["per_trace_r"]
        p_r = eval_pipeline["regions"][name]["per_trace_r"]
        print(f"{name:<36}{b_r2:>13.3f}{p_r2:>13.3f}{b_r:>12.3f}{p_r:>12.3f}")
    print(f"{'FULL 15,000-SAMPLE WINDOW':<36}{eval_baseline['full_window_r2']:>13.3f}"
          f"{eval_pipeline['full_window_r2']:>13.3f}{eval_baseline['full_window_r']:>12.3f}"
          f"{eval_pipeline['full_window_r']:>12.3f}")

    # 6. Save Device Profile
    os.makedirs(PROFILES_DIR, exist_ok=True)
    profile_path = os.path.join(PROFILES_DIR, "cortex_m0_full_round.npz")
    counts = {}
    for l in logs_tr:
        for e in l:
            c = instruction_class(e)
            counts[c] = counts.get(c, 0) + 1
    # Note: DeviceProfile standard uses 12 features; save metadata and profile
    profile = DeviceProfile.from_synthesizer(
        synth_baseline, samples_per_cycle=15.584,
        noise_std=float(synth_pipeline.noise_std.mean()),
        class_event_counts=counts,
        metadata={
            "build": "tiny-AES gcc 7.2.1 -Os",
            "samples_per_cycle": 15.584,
            "trained_window": [lo, hi],
            "n_train": N_TRAIN,
            "pipeline_context_available": True
        }
    )
    profile.save(profile_path)
    print(f"\n[2.5] Saved full-round device profile to {profile_path}")

    # 7. Generate Visualization Plot
    fig, axes = plt.subplots(3, 1, figsize=(15, 11))
    x = np.arange(T)

    # Panel 1: Full 15,000-sample comparison (Held-out Mean vs Model B)
    axes[0].plot(x[lo:hi], mean_te[lo:hi] * 1e3, "k", lw=0.6, label="Physical Measured Mean (Held-Out N=500)")
    axes[0].plot(x[lo:hi], eval_pipeline["synth_mean"][lo:hi] * 1e3, "r", lw=0.6, alpha=0.85, label="Model B (Pipeline Context)")
    for cut in (2150, 6300, 10500):
        axes[0].axvline(cut, color="gray", ls=":", lw=1.0)
    axes[0].set_title(f"Full-Round Trace Match (15k Window): Held-Out R2={eval_pipeline['full_window_r2']:.3f}, Per-Trace r={eval_pipeline['full_window_r']:.3f}",
                      fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Power (mV)")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.3)

    # Panel 2: Region Zoom (AddRoundKey & SubBytes, samples 1500 to 4500)
    z1_lo, z1_hi = 1500, 4500
    axes[1].plot(x[z1_lo:z1_hi], mean_te[z1_lo:z1_hi] * 1e3, "k", lw=0.8, label="Physical Measured")
    axes[1].plot(x[z1_lo:z1_hi], eval_pipeline["synth_mean"][z1_lo:z1_hi] * 1e3, "r", lw=0.8, alpha=0.9, label="Pipeline Model")
    axes[1].plot(x[z1_lo:z1_hi], eval_baseline["synth_mean"][z1_lo:z1_hi] * 1e3, "b--", lw=0.7, alpha=0.7, label="Baseline Model")
    axes[1].axvline(2150, color="gray", ls=":", lw=1.2, label="ARK -> SubBytes Boundary")
    axes[1].set_title("Zoom Region 1: AddRoundKey & First 8 S-box Lookups", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Power (mV)")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)

    # Panel 3: Region Zoom (MixColumns & Round 2, samples 8000 to 12000)
    z2_lo, z2_hi = 8000, 12000
    axes[2].plot(x[z2_lo:z2_hi], mean_te[z2_lo:z2_hi] * 1e3, "k", lw=0.8, label="Physical Measured")
    axes[2].plot(x[z2_lo:z2_hi], eval_pipeline["synth_mean"][z2_lo:z2_hi] * 1e3, "r", lw=0.8, alpha=0.9, label="Pipeline Model")
    axes[2].plot(x[z2_lo:z2_hi], eval_baseline["synth_mean"][z2_lo:z2_hi] * 1e3, "b--", lw=0.7, alpha=0.7, label="Baseline Model")
    axes[2].axvline(10500, color="gray", ls=":", lw=1.2, label="Round 1 MixColumns -> Round 2 Boundary")
    axes[2].set_title("Zoom Region 2: MixColumns & Round 2 Preamble", fontsize=10, fontweight="bold")
    axes[2].set_xlabel("Oscilloscope Sample Index", fontsize=10)
    axes[2].set_ylabel("Power (mV)")
    axes[2].legend(loc="upper right")
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(RESULTS_DIR, "step2_full_round_match.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"[2.6] Saved full-round match plot to {plot_path}")

    # 8. Save JSON Results
    results = {
        "status": "COMPLETED",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "firmware": "tiny_aes_m0_device.elf",
        "samples_per_cycle": 15.584,
        "n_train_traces": N_TRAIN,
        "n_test_traces": N_TEST,
        "window": list(FULL_WINDOW),
        "baseline_model": {
            "full_window_r2": eval_baseline["full_window_r2"],
            "full_window_r": eval_baseline["full_window_r"],
            "regions": eval_baseline["regions"],
            "rho_sbox_median": eval_baseline["rho_sbox_median"],
            "cpa_bytes_recovered": eval_baseline["cpa_bytes_recovered"]
        },
        "pipeline_context_model": {
            "full_window_r2": eval_pipeline["full_window_r2"],
            "full_window_r": eval_pipeline["full_window_r"],
            "regions": eval_pipeline["regions"],
            "rho_sbox_median": eval_pipeline["rho_sbox_median"],
            "cpa_bytes_recovered": eval_pipeline["cpa_bytes_recovered"]
        },
        "ablation_summary": {
            "r2_gain_full_window": eval_pipeline["full_window_r2"] - eval_baseline["full_window_r2"],
            "r_gain_full_window": eval_pipeline["full_window_r"] - eval_baseline["full_window_r"]
        }
    }
    json_path = os.path.join(RESULTS_DIR, "step2_full_round_model.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {json_path}")
    print(f"Elapsed: {time.time() - t0:.1f}s\n")
    return results


if __name__ == "__main__":
    main()
