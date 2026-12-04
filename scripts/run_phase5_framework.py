"""
LEGACY: phase-5 framework run with the -O2 rebuild at 21.25 samples/cycle.

Phase 5: instruction-level leakage prediction on the REAL firmware.

Pipeline (components A-G):
  A  Firmware input      - inspect tiny-AES-c source (aes.c)
  B  Execution           - run the compiled tiny-AES-c (Cortex-M0, -O2) in the cycle-accurate
                           emulator for every plaintext; timing fixed from the data
                           (21.25 samples/cycle, first S-box lookup at sample 2286)
  C  Leakage features    - per instruction: class (ALU / load RAM / load flash / store /
                           branch taken / not taken / push-pop) + HW/HD switching features
  D  Trace synthesizer   - pulse shapes learned from training traces (ridge least squares):
                           instruction model (shared waveform) + data model (per-trace leakage)
  E  Measured traces     - training / held-out partitions of the 10,000 traces
  F  Evaluation          - on held-out traces AND held-out samples, inside the verified window
  G  Reporting           - CSV / JSON / figures in results/

Verified window: samples 2150-6300 (round-1 SubBytes). There the compiled code is checked to
match the device timing (all 16 S-box peaks within ~1 sample). Outside it, the device's
AddRoundKey / MixColumns timing differs from this build (different compiler/flags), so those
samples are reported separately and not used for fitting.

Run from the project root:  python scripts/run_phase5_framework.py
"""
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

from framework.firmware.firmware_input import FirmwareInputModule
from framework.firmware.firmware_aes_pipeline import (
    FirmwareAESPipeline, MEASURED_SBOX_PEAKS, SAMPLES_PER_CYCLE, FIRST_SBOX_SAMPLE,
)
from framework.waveform.trace_synthesizer import InstructionTraceSynthesizer, instruction_class
from framework.reporting.reporting_module import ReportingModule
from framework.paths import TRACES_PATH, PLAINTEXTS_PATH, AES_C_SOURCE_PATH

RECOVERED_KEY = np.frombuffer(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"), dtype=np.uint8)

TRAIN_POOL = (0, 6000)        # traces available for training
TEST_POOL = (6000, 10000)     # held-out traces
N_TRAIN, N_TEST = 1000, 500   # traces emulated per partition
VERIFIED_WINDOW = (2150, 6300)
HOLDOUT_BLOCK = 500           # alternate 500-sample blocks: fit on even, evaluate on odd
RIDGE_ALPHA = 1e-2
TIMING_TOLERANCE = 3          # samples


def chunked_mean(traces, lo, hi, chunk=1000):
    total = np.zeros(traces.shape[1])
    for s in range(lo, hi, chunk):
        total += np.asarray(traces[s:min(s + chunk, hi)], dtype=np.float64).sum(axis=0)
    return total / (hi - lo)


def r2(pred, meas):
    return float(1.0 - np.sum((meas - pred) ** 2) / np.sum((meas - meas.mean()) ** 2))


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def column_corr(P, R):
    Pc, Rc = P - P.mean(0), R - R.mean(0)
    return (Pc * Rc).sum(0) / np.sqrt((Pc ** 2).sum(0) * (Rc ** 2).sum(0) + 1e-30)


def run_phase5():
    print("=" * 70)
    print("PHASE 5: INSTRUCTION-LEVEL LEAKAGE PREDICTION (REAL FIRMWARE)")
    print("=" * 70)
    t_start = time.time()
    reporting = ReportingModule("results")
    rng = np.random.default_rng(2025)

    # A. Firmware input -------------------------------------------------------------
    print("\n[A] Firmware source analysis...")
    c_info = FirmwareInputModule().inspect_c_source(AES_C_SOURCE_PATH)
    print(f"    {c_info['detected_implementation']}; S-box table present: {c_info['contains_sbox_table']}")

    # B. Execution of the real firmware -----------------------------------------------
    print("\n[B] Emulating compiled tiny-AES-c (Cortex-M0, -O2)...")
    with open(PLAINTEXTS_PATH) as f:
        plaintexts = np.array([list(bytes.fromhex(l.strip())) for l in f if l.strip()], dtype=np.uint8)
    traces = np.load(TRACES_PATH, mmap_mode="r")
    T = traces.shape[1]

    pipe = FirmwareAESPipeline(RECOVERED_KEY)
    full = pipe.run_trace_simulation(plaintexts[0])
    lookups = pipe.round1_sbox_lookups(full["execution_log"])
    timing_err = [full["execution_log"][l["event_index"]]["sample"] - MEASURED_SBOX_PEAKS[l["byte"]] for l in lookups]
    max_timing_err = float(np.max(np.abs(timing_err)))
    print(f"    Full encryption: {full['total_instructions']} instructions, {full['total_cycles']} cycles")
    print(f"    Timing: {SAMPLES_PER_CYCLE} samples/cycle, first S-box at {FIRST_SBOX_SAMPLE}; "
          f"max S-box peak error {max_timing_err:.1f} samples")
    if max_timing_err > TIMING_TOLERANCE:
        raise RuntimeError("Firmware timing does not match the measured S-box peaks - "
                           "run scripts/validate_firmware_timing.py")

    n_instr = pipe.instructions_until_sample(plaintexts[0], T + 100)
    train_idx = np.sort(rng.choice(np.arange(*TRAIN_POOL), N_TRAIN, replace=False))
    test_idx = np.sort(rng.choice(np.arange(*TEST_POOL), N_TEST, replace=False))
    t0 = time.time()
    logs_train = [pipe.run_trace_simulation(plaintexts[i], n_instr)["execution_log"] for i in train_idx]
    logs_test = [pipe.run_trace_simulation(plaintexts[i], n_instr)["execution_log"] for i in test_idx]
    print(f"    Emulated {N_TRAIN} training + {N_TEST} held-out plaintexts "
          f"({n_instr} instructions each, {time.time() - t0:.1f}s)")

    # E. Measured traces ---------------------------------------------------------------
    print("\n[E] Loading measured traces...")
    mean_train = chunked_mean(traces, *TRAIN_POOL)
    mean_test = chunked_mean(traces, *TEST_POOL)
    Y_train = np.asarray(traces[train_idx], dtype=np.float64)
    Y_test = np.asarray(traces[test_idx], dtype=np.float64)

    window = np.zeros(T, bool); window[VERIFIED_WINDOW[0]:VERIFIED_WINDOW[1]] = True
    fit_mask = window & ((np.arange(T) // HOLDOUT_BLOCK) % 2 == 0)
    holdout = window & ~fit_mask
    print(f"    Verified window {VERIFIED_WINDOW}: {fit_mask.sum()} fit samples, {holdout.sum()} held-out samples")

    # C/D. Fit the trace synthesizer ------------------------------------------------------
    print("\n[C/D] Fitting instruction + data pulse shapes on training traces...")
    synth = InstructionTraceSynthesizer(T, ridge_alpha=RIDGE_ALPHA).fit(
        logs_train, Y_train, mean_train, mean_fit_mask=fit_mask, data_fit_mask=fit_mask)
    pred_mean = synth.predict_mean()
    P_test = np.stack([synth.predict_data(l) for l in logs_test])
    synth_test = pred_mean[None, :] + P_test

    # F. Evaluation ----------------------------------------------------------------------
    print("\n[F] Evaluation on held-out traces and held-out samples...")
    rho = column_corr(P_test, Y_test - mean_train)
    peak_rho = {int(b): float(rho[MEASURED_SBOX_PEAKS[b]]) for b in range(16)}
    outside = ~window

    metrics = {
        "verified_window": list(VERIFIED_WINDOW),
        "instruction_model_mean_waveform": {
            "r2_heldout_samples": r2(pred_mean[holdout], mean_test[holdout]),
            "pearson_heldout_samples": corr(pred_mean[holdout], mean_test[holdout]),
            "r2_full_window": r2(pred_mean[window], mean_test[window]),
        },
        "full_synthetic_trace_vs_measured": {
            "mean_per_trace_pearson_heldout": float(np.mean(
                [corr(synth_test[i][holdout], Y_test[i][holdout]) for i in range(N_TEST)])),
            "mean_per_trace_r2_heldout": float(np.mean(
                [r2(synth_test[i][holdout], Y_test[i][holdout]) for i in range(N_TEST)])),
            "reference_measured_mean_pearson": float(np.mean(
                [corr(mean_train[holdout], Y_test[i][holdout]) for i in range(N_TEST)])),
        },
        "data_model_leakage": {
            "max_rho_heldout_samples": float(rho[holdout].max()),
            "p99_rho_heldout_samples": float(np.percentile(rho[holdout], 99)),
            "rho_at_measured_sbox_peaks": peak_rho,
            "median_rho_at_sbox_peaks": float(np.median(list(peak_rho.values()))),
        },
        "outside_verified_window": {
            "note": "Device AddRoundKey/MixColumns timing differs from this -O2 build; not fitted.",
            "r2_mean_waveform": r2(pred_mean[outside], mean_test[outside]),
            "max_rho": float(rho[outside].max()),
        },
    }
    m, f, d = (metrics["instruction_model_mean_waveform"], metrics["full_synthetic_trace_vs_measured"],
               metrics["data_model_leakage"])
    print(f"    Shared waveform (held-out samples): R^2 = {m['r2_heldout_samples']:.3f}, r = {m['pearson_heldout_samples']:.3f}")
    print(f"    Synthetic vs measured trace (held-out traces & samples): mean r = {f['mean_per_trace_pearson_heldout']:.3f}"
          f"  (measured mean trace itself: {f['reference_measured_mean_pearson']:.3f})")
    print(f"    Data leakage correlation rho: max {d['max_rho_heldout_samples']:.3f} on held-out samples, "
          f"median {d['median_rho_at_sbox_peaks']:.3f} at the 16 S-box peaks")
    print(f"    Outside verified window (not fitted): mean-waveform R^2 = "
          f"{metrics['outside_verified_window']['r2_mean_waveform']:.3f}")

    # G. Reporting -----------------------------------------------------------------------
    print("\n[G] Writing results...")
    lo, hi = VERIFIED_WINDOW
    x = np.arange(T)
    example = synth.synthesize(logs_test[0], noise=True, rng=rng)

    fig, axes = plt.subplots(3, 1, figsize=(14, 11))
    ax = axes[0]
    ax.plot(x[lo:hi], Y_test[0][lo:hi] * 1e3, color="black", lw=0.8, label="Measured trace (held-out)")
    ax.plot(x[lo:hi], example[lo:hi] * 1e3, color="#d62728", lw=0.8, alpha=0.8,
            label="Synthetic trace (same plaintext, model noise added)")
    ax.set_title("Real-firmware synthetic trace vs measured trace - round-1 SubBytes window")
    ax.set_ylabel("mV"); ax.legend(loc="upper right"); ax.grid(alpha=0.3)

    ax = axes[1]
    zl, zh = 2200, 2800
    ax.plot(x[zl:zh], mean_test[zl:zh] * 1e3, color="black", lw=1.2, label="Measured mean (held-out traces)")
    ax.plot(x[zl:zh], pred_mean[zl:zh] * 1e3, color="#1f77b4", lw=1.2, ls="--", label="Instruction model")
    for b0 in range(zl - zl % HOLDOUT_BLOCK, zh, HOLDOUT_BLOCK):
        if (b0 // HOLDOUT_BLOCK) % 2 == 1:
            ax.axvspan(max(b0, zl), min(b0 + HOLDOUT_BLOCK, zh), color="grey", alpha=0.12)
    ax.set_title("Zoom: shared waveform (shaded = held-out samples, not used for fitting)")
    ax.set_ylabel("mV"); ax.legend(loc="upper right"); ax.grid(alpha=0.3)

    ax = axes[2]
    ax.plot(x[lo:hi], rho[lo:hi], color="#2ca02c", lw=0.8)
    for p in MEASURED_SBOX_PEAKS:
        ax.axvline(p, color="grey", ls=":", lw=0.8)
    ax.set_title("Data model: correlation between predicted and measured per-trace leakage "
                 "(held-out traces; dotted = measured S-box CPA peaks)")
    ax.set_xlabel("Sample index"); ax.set_ylabel("rho"); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/predicted_vs_measured_waveform.png", dpi=180)
    plt.close()

    # Instruction-level trace for one plaintext (full encryption)
    rows = []
    for idx, evt in enumerate(full["execution_log"]):
        rows.append({
            "event_id": idx, "address": hex(evt["address"]), "mnemonic": evt["mnemonic"],
            "op_str": evt["op_str"], "class": instruction_class(evt), "cycles": evt["cycles"],
            "start_cycle": evt["start_cycle"], "sample": round(evt["sample"], 2),
            "simulated_reg_hd": evt["simulated_reg_hd"], "simulated_mem_data_hw": evt["simulated_mem_data_hw"],
        })
    reporting.export_csv("instruction_execution_trace.csv", list(rows[0].keys()), rows)

    summary = {
        "framework_status": "Real-firmware pipeline (components A-G)",
        "firmware_analysis": c_info,
        "firmware": full["firmware"],
        "execution_summary": {
            "traced_instructions": full["total_instructions"],
            "traced_cycles": full["total_cycles"],
            "samples_per_cycle": SAMPLES_PER_CYCLE,
            "first_sbox_sample": FIRST_SBOX_SAMPLE,
            "max_sbox_timing_error_samples": max_timing_err,
        },
        "fit": {"n_train_traces": N_TRAIN, "n_test_traces": N_TEST, "ridge_alpha": RIDGE_ALPHA,
                "holdout_block_samples": HOLDOUT_BLOCK, "train_pool": list(TRAIN_POOL), "test_pool": list(TEST_POOL)},
        "evaluation": metrics,
    }
    reporting.export_json("phase5_framework_summary.json", summary)
    print("    results/predicted_vs_measured_waveform.png, results/instruction_execution_trace.csv, "
          "results/phase5_framework_summary.json")
    print(f"\nPhase 5 completed in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    run_phase5()
