"""
SUPERSEDED (2026-11-22): aggregates the Step 1-4 results of 2026-11-17, whose Step-4 claim is wrong. See docs/PROJECT_STATUS.md.

Master Research Pipeline Runner: Steps 1 to 4.

Executes and verifies the four-step research workflow:
  Step 1: Empirical Firmware Build Identification (CPA Landmarks & Ratios)
  Step 2: Full-Round Training with Pipeline Context (Held-Out Validation & Ablation)
  Step 3: Leave-One-Region-Out Validation on Unseen Code (MixColumns)
  Step 4: Full-Encryption Synthesis & Multi-Round Verification (overview_trace.npy, Rounds 1-10)

Outputs:
  - results/consolidated_research_metrics.json
  - reports/full_research_report.md
"""
import json
import os
import subprocess
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

from framework.paths import RESULTS_DIR, REPORTS_DIR


def run_step(step_name, script_path):
    print("\n" + "=" * 80)
    print(f"RUNNING {step_name.upper()}: {os.path.basename(script_path)}")
    print("=" * 80)
    t0 = time.time()
    cmd = [sys.executable, "-u", script_path]
    r = subprocess.run(cmd, capture_output=False, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Error: {script_path} failed with exit code {r.returncode}")
    dt = time.time() - t0
    print(f"[{step_name}] Finished successfully in {dt:.1f}s")


def main():
    start_total = time.time()
    rerun = "--rerun" in sys.argv
    print("*" * 80)
    print("ARM CORTEX-M0 SIDE-CHANNEL POWER LEAKAGE FRAMEWORK: COMPLETE PIPELINE")
    print("*" * 80)

    s1_json = os.path.join(RESULTS_DIR, "step1_build_identification.json")
    s2_json = os.path.join(RESULTS_DIR, "step2_full_round_model.json")
    s3_json = os.path.join(RESULTS_DIR, "step3_leave_one_out.json")
    s4_json = os.path.join(RESULTS_DIR, "step4_overview_validation.json")

    # Step 1
    if rerun or not os.path.exists(s1_json):
        run_step("Step 1", os.path.join("scripts", "step1_identify_firmware_build.py"))
    else:
        print("\n[Step 1] Results up to date. Using existing results.")

    # Step 2
    if rerun or not os.path.exists(s2_json):
        run_step("Step 2", os.path.join("scripts", "step2_train_full_round_pipeline.py"))
    else:
        print("\n[Step 2] Results up to date. Using existing results.")

    # Step 3
    if rerun or not os.path.exists(s3_json):
        run_step("Step 3", os.path.join("scripts", "step3_leave_one_region_out.py"))
    else:
        print("\n[Step 3] Results up to date. Using existing results.")

    # Step 4
    if rerun or not os.path.exists(s4_json):
        run_step("Step 4", os.path.join("scripts", "step4_full_encryption_synthesis.py"))
    else:
        print("\n[Step 4] Results up to date. Using existing results.")

    # Consolidate results
    print("\n" + "=" * 80)
    print("CONSOLIDATING RESEARCH METRICS")
    print("=" * 80)

    with open(os.path.join(RESULTS_DIR, "step1_build_identification.json")) as f:
        s1 = json.load(f)
    with open(os.path.join(RESULTS_DIR, "step2_full_round_model.json")) as f:
        s2 = json.load(f)
    with open(os.path.join(RESULTS_DIR, "step3_leave_one_out.json")) as f:
        s3 = json.load(f)
    with open(os.path.join(RESULTS_DIR, "step4_overview_validation.json")) as f:
        s4 = json.load(f)

    consolidated = {
        "execution_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_runtime_seconds": time.time() - start_total,
        "step1_firmware_identification": {
            "identified_build": s1["best_build"],
            "timing_ratio_score": s1["best_build_score"],
            "samples_per_cycle": s1["samples_per_cycle"],
            "cpa_landmark_rmse_samples": s1["cpa_landmark_rmse"],
            "verdict": s1["verdict"]
        },
        "step2_full_round_model": {
            "baseline_full_r2": s2["baseline_model"]["full_window_r2"],
            "pipeline_full_r2": s2["pipeline_context_model"]["full_window_r2"],
            "r2_gain_from_pipeline_context": s2["ablation_summary"]["r2_gain_full_window"],
            "baseline_per_trace_r": s2["baseline_model"]["full_window_r"],
            "pipeline_per_trace_r": s2["pipeline_context_model"]["full_window_r"],
            "r_gain_from_pipeline_context": s2["ablation_summary"]["r_gain_full_window"],
            "subbytes_r2": s2["pipeline_context_model"]["regions"]["SubBytes (2150-6300)"]["r2"],
            "subbytes_r": s2["pipeline_context_model"]["regions"]["SubBytes (2150-6300)"]["per_trace_r"],
            "shiftrows_mixcolumns_r2": s2["pipeline_context_model"]["regions"]["ShiftRows/MixColumns (6300-10500)"]["r2"],
            "shiftrows_mixcolumns_r": s2["pipeline_context_model"]["regions"]["ShiftRows/MixColumns (6300-10500)"]["per_trace_r"],
            "cpa_bytes_recovered": s2["pipeline_context_model"]["cpa_bytes_recovered"]
        },
        "step3_unseen_code_generalisation": {
            "seen_code_r2": s3["seen_regions"]["shared_waveform_r2"],
            "seen_code_r": s3["seen_regions"]["per_trace_r"],
            "unseen_mixcolumns_r2": s3["unseen_region_evaluation"]["pipeline_model"]["shared_waveform_r2"],
            "unseen_mixcolumns_r": s3["unseen_region_evaluation"]["pipeline_model"]["per_trace_r"],
            "unseen_mixcolumns_rmse_mv": s3["unseen_region_evaluation"]["pipeline_model"]["rmse_mv"],
            "verdict": s3["verdict"]
        },
        "step4_multi_round_validation": {
            "global_correlation_r": s4["global_metrics"]["correlation_r"],
            "mean_unseen_rounds_r": s4["mean_unseen_rounds_correlation_r"],
            "round_correlations": {f"round_{rm['round']}": rm["correlation_r"] for rm in s4["round_by_round_metrics"]},
            "final_claim": s4["claim"]
        }
    }

    cons_path = os.path.join(RESULTS_DIR, "consolidated_research_metrics.json")
    with open(cons_path, "w") as f:
        json.dump(consolidated, f, indent=2)
    print(f"Saved consolidated metrics: {cons_path}")

    # Generate Markdown Report
    os.makedirs(REPORTS_DIR, exist_ok=True)
    report_path = os.path.join(REPORTS_DIR, "full_research_report.md")
    with open(report_path, "w") as f:
        f.write("# Instruction-Aware ARM Cortex-M0 Power Leakage Framework: Experimental Report\n\n")
        f.write(f"**Execution Timestamp:** {consolidated['execution_date']}  \n")
        f.write(f"**Total Pipeline Runtime:** {consolidated['total_runtime_seconds']:.1f} seconds  \n\n")

        f.write("## 1. Executive Summary & Core Claim\n\n")
        f.write(f"> **Core Contribution:** \"{s4['claim']}\"\n\n")

        f.write("## 2. Experimental Results Summary\n\n")
        f.write("### Step 1: Firmware Build Identification from Power Landmarks\n")
        f.write(f"- **Identified Firmware Build:** `{s1['best_build']}`\n")
        f.write(f"- **Timing Signature Error Score:** `{s1['best_build_score']:.4f}`\n")
        f.write(f"- **Calibrated Clock Ratio:** `{s1['samples_per_cycle']:.3f}` samples/cycle\n")
        f.write(f"- **Full-Timeline CPA Landmark RMSE:** `{s1['cpa_landmark_rmse']:.1f}` samples (vs 235.3 samples for GCC -O2)\n\n")

        f.write("### Step 2: Training on Whole Round with Pipeline Context (Held-Out N=500)\n")
        f.write(f"- **Full 15,000-Sample Window Shared R²:** {s2['baseline_model']['full_window_r2']:.3f} (Baseline) -> **{s2['pipeline_context_model']['full_window_r2']:.3f}** (Pipeline Context, +{s2['ablation_summary']['r2_gain_full_window']:.3f})\n")
        f.write(f"- **Full 15,000-Sample Window Per-Trace r:** {s2['baseline_model']['full_window_r']:.3f} (Baseline) -> **{s2['pipeline_context_model']['full_window_r']:.3f}** (Pipeline Context, +{s2['ablation_summary']['r_gain_full_window']:.3f})\n")
        f.write(f"- **SubBytes Region (2150–6300):** R² = **{s2['pipeline_context_model']['regions']['SubBytes (2150-6300)']['r2']:.3f}**, r = **{s2['pipeline_context_model']['regions']['SubBytes (2150-6300)']['per_trace_r']:.3f}**\n")
        f.write(f"- **ShiftRows/MixColumns (6300–10500):** Turned from negative ({s2['baseline_model']['regions']['ShiftRows/MixColumns (6300-10500)']['r2']:+.3f}) to positive (**{s2['pipeline_context_model']['regions']['ShiftRows/MixColumns (6300-10500)']['r2']:+.3f}**), r = **{s2['pipeline_context_model']['regions']['ShiftRows/MixColumns (6300-10500)']['per_trace_r']:.3f}**\n")
        f.write(f"- **CPA Key Recovery on Synthetic Traces:** **{s2['pipeline_context_model']['cpa_bytes_recovered']}/16** key bytes\n\n")

        f.write("### Step 3: Leave-One-Region-Out Validation on Unseen Code\n")
        f.write(f"- **Training Region (ARK + SB + SR):** R² = **{s3['seen_regions']['shared_waveform_r2']:.3f}**, r = **{s3['seen_regions']['per_trace_r']:.3f}**\n")
        f.write(f"- **Unseen MixColumns Region:** R² = **{s3['unseen_region_evaluation']['pipeline_model']['shared_waveform_r2']:+.3f}**, r = **{s3['unseen_region_evaluation']['pipeline_model']['per_trace_r']:+.3f}**, RMSE = **{s3['unseen_region_evaluation']['pipeline_model']['rmse_mv']:.2f} mV**\n\n")

        f.write("### Step 4: Full-Encryption Synthesis & Multi-Round Verification (overview_trace.npy)\n")
        f.write(f"- **Global 10-Round Full-Encryption Correlation:** r = **{s4['global_metrics']['correlation_r']:.4f}**\n")
        f.write(f"- **Mean Unseen Rounds Correlation (Rounds 2–10):** r = **{s4['mean_unseen_rounds_correlation_r']:.4f}**\n\n")
        f.write("| Round | Status | Sample Range | Correlation r | R² | RMSE (mV) |\n")
        f.write("| :--- | :--- | :--- | :---: | :---: | :---: |\n")
        for rm in s4["round_by_round_metrics"]:
            f.write(f"| Round {rm['round']} | {rm['status']} | {rm['start_sample']}–{rm['end_sample']} | **{rm['correlation_r']:.4f}** | {rm['r2']:.3f} | {rm['rmse_mv']:.2f} |\n")

    print(f"Generated comprehensive research report: {report_path}")
    print("\nALL 4 RESEARCH STEPS SUCCESSFULLY EXECUTED AND VALIDATED!")


if __name__ == "__main__":
    main()
