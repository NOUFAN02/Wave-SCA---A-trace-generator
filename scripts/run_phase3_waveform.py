import sys
import os
import json
sys.path.insert(0, os.path.abspath("."))

import numpy as np
import matplotlib
matplotlib.use("Agg") # Non-interactive headless backend
import matplotlib.pyplot as plt

from framework.waveform.waveform_analyzer import WaveformAnalyzer
from framework.cpa.cpa_engine import CPAEngine
from framework.models.leakage_models import SBoxOutputHW

def run_phase3():
    print("=" * 65)
    print("PHASE 3: WAVEFORM AND LEAKAGE LOCALIZATION INVESTIGATION")
    print("=" * 65)

    analyzer = WaveformAnalyzer("data/trace_set_10k.npy")
    cpa = CPAEngine("data/trace_set_10k.npy")
    hw = SBoxOutputHW()

    with open("data/plaintext_new.txt", "r") as f:
        plaintexts = np.array([
            list(bytes.fromhex(line.strip()))
            for line in f if line.strip()
        ], dtype=np.uint8)

    # 1. Compute Mean and Standard Deviation Profile
    print("\n[3.1] Computing sample-wise mean and standard deviation...")
    mean_trace, std_trace = analyzer.compute_mean_and_std(num_traces=2000)
    print(f"Full trace: 15,000 samples. Mean amplitude: {np.mean(mean_trace):.6f}, Mean std: {np.mean(std_trace):.6f}")

    # Plot 1: Individual Traces vs Mean
    print("\n[3.2] Generating Individual Traces & Mean plot...")
    plt.figure(figsize=(14, 5))
    for i in range(5):
        plt.plot(analyzer.traces[i, :2000], alpha=0.4, linewidth=0.8, label=f"Trace {i}" if i < 3 else None)
    plt.plot(mean_trace[:2000], color="black", linewidth=1.5, label="Mean Trace (N=2000)")
    plt.title("Measured Power Traces (First 2,000 Samples) - Alignment & Baseline Noise")
    plt.xlabel("Sample Index")
    plt.ylabel("Measured Amplitude (V)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig("results/individual_traces.png", dpi=200)
    plt.close()

    # Plot 2: Full Mean and Standard Deviation Profiles
    print("\n[3.3] Generating Full Mean & Standard Deviation profile...")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    ax1.plot(mean_trace, color="#1f77b4", linewidth=1.0)
    ax1.set_title("Full Trace Mean Amplitude Profile (15,000 Samples)")
    ax1.set_ylabel("Amplitude (V)")
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.plot(std_trace, color="#d62728", linewidth=1.0)
    ax2.set_title("Full Trace Sample-Wise Standard Deviation Profile (Variance / Data Activity)")
    ax2.set_xlabel("Sample Index")
    ax2.set_ylabel("Standard Deviation (V)")
    ax2.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("results/mean_and_std_profile.png", dpi=200)
    plt.close()

    # 2. Spectral Analysis
    print("\n[3.4] Performing spectral / clock period autocorrelation analysis...")
    spectral_info = analyzer.analyze_spectral_characteristics(sample_window=(2000, 3000))
    print(f"Estimated clock period in samples: {spectral_info['estimated_clock_period_samples']:.1f}")
    print(f"Autocorrelation peak lags: {spectral_info['peak_lags']}")

    # 3. Zoom into samples 2200..2400 (Investigating 2285 and 2324)
    print("\n[3.5] High-resolution investigation of Bipolar Peaks (Samples 2285 and 2324)...")
    res_zoom = cpa.run_cpa(
        plaintexts=plaintexts,
        byte_idx=0,
        leakage_model=hw,
        trace_indices=np.arange(2000),
        sample_range=(2200, 2400),
        sample_step=1
    )
    corr_0xCA_zoom = res_zoom["correlation_matrix"][0xCA]
    samples_zoom = np.arange(2200, 2400)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    ax1.plot(samples_zoom, mean_trace[2200:2400], color="black", linewidth=1.2)
    ax1.set_title("Mean Measured Waveform (Samples 2200 - 2400)")
    ax1.set_ylabel("Amplitude (V)")
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.plot(samples_zoom, std_trace[2200:2400], color="#d62728", linewidth=1.2)
    ax2.set_title("Sample-Wise Standard Deviation (Data-Dependent Activity)")
    ax2.set_ylabel("Std Dev (V)")
    ax2.grid(True, linestyle="--", alpha=0.5)

    ax3.plot(samples_zoom, corr_0xCA_zoom, color="#2ca02c", linewidth=1.5, label="HW(SBox(P[0] ^ 0xCA)) Correlation")
    ax3.axvline(2285, color="blue", linestyle=":", label="Positive Peak (Sample 2285, r=+0.383)")
    ax3.axvline(2324, color="red", linestyle=":", label="Negative Peak (Sample 2324, r=-0.349)")
    ax3.axhline(0, color="grey", linewidth=0.8)
    ax3.set_title("Pearson Correlation Profile (Byte 0 Candidate 0xCA)")
    ax3.set_xlabel("Sample Index")
    ax3.set_ylabel("Correlation (r)")
    ax3.legend(loc="upper right")
    ax3.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("results/samples_2285_2324_detail.png", dpi=200)
    plt.close()

    # 4. Column 0 Progression Plot (Bytes 0, 4, 8, 12)
    print("\n[3.6] Visualizing Column 0 (Bytes 0, 4, 8, 12) 234-Sample Temporal Periodic Spacing...")
    col0_bytes = [0, 4, 8, 12]
    col0_corrs = []
    col0_keys = [0xCA, 0xDE, 0xCA, 0xDE]
    
    plt.figure(figsize=(14, 5))
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    
    for b_idx, k_cand, color in zip(col0_bytes, col0_keys, palette):
        r = cpa.run_cpa(
            plaintexts=plaintexts,
            byte_idx=b_idx,
            leakage_model=hw,
            trace_indices=np.arange(2000),
            sample_range=(2100, 3200),
            sample_step=1
        )
        profile = r["correlation_matrix"][k_cand]
        plt.plot(np.arange(2100, 3200), profile, label=f"Byte {b_idx} (Key 0x{k_cand:02X})", color=color, linewidth=1.5)

    plt.axvline(2286, color="#1f77b4", linestyle="--", alpha=0.7)
    plt.axvline(2520, color="#ff7f0e", linestyle="--", alpha=0.7)
    plt.axvline(2754, color="#2ca02c", linestyle="--", alpha=0.7)
    plt.axvline(2988, color="#d62728", linestyle="--", alpha=0.7)
    
    plt.title("Column 0 Execution Progression: Sequential S-Box Lookups at Constant 234-Sample Intervals")
    plt.xlabel("Sample Index")
    plt.ylabel("Pearson Correlation")
    plt.legend(loc="upper right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("results/subbytes_column0_progression.png", dpi=200)
    plt.close()

    # 5. Group Leakage Comparison across 5 Trace Groups
    print("\n[3.7] Evaluating Peak Stability across 5 Independent Groups...")
    group_corrs = []
    plt.figure(figsize=(14, 5))
    
    for g in range(5):
        indices = np.arange(g * 2000, (g + 1) * 2000)
        r = cpa.run_cpa(
            plaintexts=plaintexts,
            byte_idx=0,
            leakage_model=hw,
            trace_indices=indices,
            sample_range=(2200, 2400),
            sample_step=1
        )
        prof = r["correlation_matrix"][0xCA]
        group_corrs.append(prof)
        plt.plot(np.arange(2200, 2400), prof, label=f"Group {g+1} (N=2000)", linewidth=1.2)

    plt.title("Correlation Profile Stability for Candidate 0xCA Across 5 Independent Trace Groups")
    plt.xlabel("Sample Index")
    plt.ylabel("Pearson Correlation")
    plt.legend(loc="upper right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("results/group_leakage_comparison.png", dpi=200)
    plt.close()

    # Evaluate peak stability metrics at 2285 and 2324 (offset relative to 2200 is 85 and 124)
    stability = analyzer.evaluate_group_stability(group_corrs, [85, 124])
    print(f"Peak 2285 Stability across 5 groups: Mean={stability['85']['mean']:.4f}, Std={stability['85']['std']:.4f}, CV={stability['85']['cv']:.4f}")
    print(f"Peak 2324 Stability across 5 groups: Mean={stability['124']['mean']:.4f}, Std={stability['124']['std']:.4f}, CV={stability['124']['cv']:.4f}")

    summary = {
        "spectral_info": spectral_info,
        "peak_samples": {
            "positive_peak": 2285,
            "negative_peak": 2324,
            "peak_separation": 2324 - 2285
        },
        "column0_timing": {
            "byte0_sample": 2286,
            "byte4_sample": 2520,
            "byte8_sample": 2754,
            "byte12_sample": 2988,
            "measured_step_samples": 234
        },
        "stability_metrics": stability
    }

    with open("results/phase3_waveform_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nPhase 3 analysis completed successfully. Artifacts saved in results/")

if __name__ == "__main__":
    run_phase3()

