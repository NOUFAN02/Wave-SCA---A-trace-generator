import sys
import os
import json
sys.path.insert(0, os.path.abspath("."))

import numpy as np
from framework.cpa.cpa_engine import CPAEngine
from framework.cpa.statistical_controls import StatisticalControls
from framework.models.leakage_models import (
    SBoxOutputHW,
    AddRoundKeyHW,
    RegisterOverwriteHD,
    SBoxBitLeakage
)

def run_phase2():
    print("=" * 65)
    print("PHASE 2: STATISTICAL LEAKAGE ANALYSIS & REUSABLE CPA MODULE")
    print("=" * 65)

    # 1. Load Plaintexts
    with open("data/plaintext_new.txt", "r") as f:
        plaintexts = np.array([
            list(bytes.fromhex(line.strip()))
            for line in f if line.strip()
        ], dtype=np.uint8)

    cpa = CPAEngine("data/trace_set_10k.npy")
    controls = StatisticalControls(cpa)
    hw_sbox = SBoxOutputHW()
    hw_ark = AddRoundKeyHW()
    hd_reg = RegisterOverwriteHD()

    # -------------------------------------------------------------------------
    # Experiment 2.1: Full 16-Byte First-Round CPA Attack
    # -------------------------------------------------------------------------
    print("\n[2.1] Executing Full 16-Byte Round-1 CPA (Training N=2000 traces)...")
    full_key_results = []
    candidates = []

    for b in range(16):
        res = cpa.run_cpa(
            plaintexts=plaintexts,
            byte_idx=b,
            leakage_model=hw_sbox,
            trace_indices=np.arange(2000),
            sample_range=(2000, 6500),
            sample_step=2
        )
        candidates.append(res["best_guess"])
        full_key_results.append({
            "byte_idx": b,
            "candidate_hex": f"0x{res['best_guess']:02X}",
            "candidate_int": res["best_guess"],
            "correlation": float(res["best_corr"]),
            "peak_sample": int(res["best_sample"]),
            "runner_up_hex": f"0x{res['runner_up']:02X}",
            "runner_up_corr": float(res["runner_up_corr"]),
            "margin": float(res["margin"])
        })
        print(f"Byte {b:2d}: Key=0x{res['best_guess']:02X}, Corr={res['best_corr']:+.4f}, Peak Sample={res['best_sample']:4d}, Margin={res['margin']:.4f}")

    recovered_key_hex = bytes(candidates).hex().upper()
    print(f"\nRecovered 16-byte Key: {recovered_key_hex}")

    # -------------------------------------------------------------------------
    # Experiment 2.2: Full Trace Sample Window CPA for Byte 0 (0..15000 samples)
    # -------------------------------------------------------------------------
    print("\n[2.2] Full 15,000-sample CPA for Byte 0 Candidate (0xCA)...")
    res_b0_full = cpa.run_cpa(
        plaintexts=plaintexts,
        byte_idx=0,
        leakage_model=hw_sbox,
        trace_indices=np.arange(10000),
        sample_range=(0, 15000),
        sample_step=1
    )
    b0_candidate = res_b0_full["best_guess"]
    b0_best_sample = res_b0_full["best_sample"]
    b0_best_corr = res_b0_full["best_corr"]
    print(f"Byte 0 Full CPA (N=10000): Candidate=0x{b0_candidate:02X}, Peak Corr={b0_best_corr:+.4f} at Sample {b0_best_sample}")

    # -------------------------------------------------------------------------
    # Experiment 2.3: Fixed-Sample CPA at Samples 2285, 2320, 2324
    # -------------------------------------------------------------------------
    print("\n[2.3] Fixed-Sample CPA Evaluation...")
    fixed_samples_to_test = [2285, 2320, 2324]
    fixed_sample_results = {}
    for samp in fixed_samples_to_test:
        fs_res = controls.fixed_sample_cpa(
            plaintexts=plaintexts,
            byte_idx=0,
            leakage_model=hw_sbox,
            sample_idx=samp,
            trace_indices=np.arange(2000)
        )
        fixed_sample_results[str(samp)] = {
            "sample": samp,
            "best_guess": f"0x{fs_res['best_guess']:02X}",
            "corr": float(fs_res["best_corr"]),
            "runner_up": f"0x{fs_res['runner_up']:02X}",
            "margin": float(fs_res["margin"]),
            "rank_0xCA": fs_res["ranking"].index(0xCA) + 1
        }
        print(f"Sample {samp:4d}: Top Guess=0x{fs_res['best_guess']:02X} (r={fs_res['best_corr']:+.4f}), Rank of 0xCA={fixed_sample_results[str(samp)]['rank_0xCA']}")

    # -------------------------------------------------------------------------
    # Experiment 2.4: Independent Train/Validation Split (2000 train vs 8000 val)
    # -------------------------------------------------------------------------
    print("\n[2.4] Independent Validation (Train N=2000 vs Val N=8000)...")
    val_res = controls.independent_validation(
        plaintexts=plaintexts,
        byte_idx=0,
        leakage_model=hw_sbox,
        train_indices=np.arange(2000),
        val_indices=np.arange(2000, 10000),
        sample_range=(2200, 2400)
    )
    print(f"Train Candidate: 0x{val_res['train_candidate']:02X} (r={val_res['train_corr']:+.4f} at sample {val_res['train_sample']})")
    print(f"Validation Candidate: 0x{val_res['val_candidate']:02X} (r={val_res['val_candidate_corr']:+.4f}, rank={val_res['val_candidate_rank']})")
    print(f"Independent Validation Confirmed: {val_res['confirmed']}")

    # -------------------------------------------------------------------------
    # Experiment 2.5: Five-Group Consistency Analysis
    # -------------------------------------------------------------------------
    print("\n[2.5] Five-Group Consistency Analysis (5 x 2000 traces)...")
    group_results = controls.group_consistency_analysis(
        plaintexts=plaintexts,
        byte_idx=0,
        leakage_model=hw_sbox,
        sample_idx=2285,
        num_groups=5,
        group_size=2000
    )
    for g in group_results:
        print(f"Group {g['group']} (traces {g['start_idx']}-{g['end_idx']}): Best=0x{g['best_guess']:02X}, r={g['best_corr']:+.4f}, margin={g['margin']:.4f}")

    # -------------------------------------------------------------------------
    # Experiment 2.6: Permutation Null Distribution Control
    # -------------------------------------------------------------------------
    print("\n[2.6] Permutation Null Distribution Control (100 shuffles)...")
    null_res = controls.permutation_null_control(
        plaintexts=plaintexts,
        byte_idx=0,
        leakage_model=hw_sbox,
        sample_idx=2285,
        num_permutations=100,
        num_traces=2000
    )
    print(f"Null Distribution Max Spurious Correlation:")
    print(f"Mean={null_res['null_max_mean']:.4f}, Std={null_res['null_max_std']:.4f}, 99th%={null_res['null_max_99th']:.4f}, Max={null_res['null_max_extreme']:.4f}")
    empirical_snr = abs(val_res['train_corr']) / null_res['null_max_99th']
    print(f"Signal-to-Spurious Ratio (Empirical Peak / Null 99th%): {empirical_snr:.2f}x")

    # -------------------------------------------------------------------------
    # Experiment 2.7: Selection Bias & Multiple Testing Correction
    # -------------------------------------------------------------------------
    print("\n[2.7] Selection Bias and Statistical Significance Thresholds...")
    bias_res = controls.selection_bias_analysis(num_traces=2000, num_hypotheses=256, num_samples=15000, alpha=0.05)
    print(f"Nominal Single-Test Threshold (alpha=0.05): |r| > {bias_res['r_single_threshold']:.4f}")
    print(f"Hypothesis-Corrected Threshold (K=256):     |r| > {bias_res['r_hypothesis_corrected_threshold']:.4f}")
    print(f"Full Space Corrected (K=256 x M=15000):     |r| > {bias_res['r_full_corrected_threshold']:.4f}")
    print(f"Observed peak correlation: |r| = {abs(val_res['train_corr']):.4f} >> {bias_res['r_full_corrected_threshold']:.4f}")

    # -------------------------------------------------------------------------
    # Experiment 2.8: Leakage Model Comparison (HW vs HD vs Bit models)
    # -------------------------------------------------------------------------
    print("\n[2.8] Comparing Leakage Models on Byte 0 (Sample Range 2000..2500)...")
    models_to_compare = [
        hw_sbox,
        hw_ark,
        hd_reg,
        SBoxBitLeakage(0),
        SBoxBitLeakage(4),
        SBoxBitLeakage(7)
    ]
    model_cmp_results = []
    for m in models_to_compare:
        m_res = cpa.run_cpa(
            plaintexts=plaintexts,
            byte_idx=0,
            leakage_model=m,
            trace_indices=np.arange(2000),
            sample_range=(2000, 2500),
            sample_step=1
        )
        model_cmp_results.append({
            "model_name": m.name,
            "best_guess_hex": f"0x{m_res['best_guess']:02X}",
            "corr": float(m_res["best_corr"]),
            "sample": int(m_res["best_sample"]),
            "margin": float(m_res["margin"]),
            "correct_0xCA": (m_res["best_guess"] == 0xCA)
        })
        print(f"Model: {m.name:25s} | Top=0x{m_res['best_guess']:02X} | Corr={m_res['best_corr']:+.4f} | Margin={m_res['margin']:.4f} | Peak Sample={m_res['best_sample']}")

    # Save summary
    summary = {
        "recovered_key_hex": recovered_key_hex,
        "full_key_results": full_key_results,
        "byte0_full_cpa": {
            "candidate": f"0x{b0_candidate:02X}",
            "peak_sample": int(b0_best_sample),
            "peak_corr": float(b0_best_corr)
        },
        "fixed_sample_results": fixed_sample_results,
        "validation_results": val_res,
        "group_consistency": group_results,
        "null_permutation_control": null_res,
        "selection_bias": bias_res,
        "model_comparison": model_cmp_results
    }

    with open("results/phase2_cpa_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nPhase 2 analysis completed successfully. Summary saved to results/phase2_cpa_summary.json")

if __name__ == "__main__":
    run_phase2()

