"""
Calibration & validation pipeline runner.

Runs the model-calibration milestones in dependency order (each script writes its
outputs to results/ or results/calibration/, which the next one reads):

    07_tvla_conformance.py       ISO/IEC 17825 TVLA leakage conformance
    08_weight_calibration.py     OLS fit of the instruction-aware model weights
    09_rlc_optimization.py       Fit of the analog RLC channel kernel
    10_calibrated_evaluation.py  Held-out test evaluation + permutation test
    11_ablation_study.py         Component ablation study

Phases 1-6 (dataset investigation ... model evaluation) are run separately with
    python scripts/run_all_experiments.py

Usage (from the project root):
    python scripts/calibration/run_calibration_pipeline.py
"""

import os
import sys
import time
import subprocess

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, "..", ".."))

SCRIPTS = [
    ("Milestone 7: ISO/IEC 17825 TVLA Leakage Conformance", "07_tvla_conformance.py"),
    ("Milestone 8: OLS Model Weight Calibration", "08_weight_calibration.py"),
    ("Milestone 9: Analog Channel RLC Kernel Optimization", "09_rlc_optimization.py"),
    ("Milestone 10: Held-Out Test Set Evaluation & Permutation Testing", "10_calibrated_evaluation.py"),
    ("Milestone 11: Systematic Ablation Study", "11_ablation_study.py"),
]


def main():
    print("=" * 80)
    print("     MODEL CALIBRATION AND VALIDATION PIPELINE")
    print("  Instruction-Aware Statistical Power Leakage Analysis for ARM Cortex-M0")
    print("=" * 80)
    print(f"Project Root: {PROJECT_ROOT}\n")

    env = os.environ.copy()
    env["PYTHONPATH"] = PROJECT_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    # Scripts print Unicode (e.g. "Δr", "R²"); force UTF-8 so redirected output
    # does not crash on Windows code pages such as cp1252.
    env["PYTHONIOENCODING"] = "utf-8"

    start_total = time.time()
    success_count = 0

    for title, script_name in SCRIPTS:
        script_path = os.path.join(SCRIPTS_DIR, script_name)
        print(f"\n>>> Running {title} [{script_name}]...")
        t0 = time.time()
        res = subprocess.run([sys.executable, script_path], cwd=PROJECT_ROOT, env=env)
        elapsed = time.time() - t0

        if res.returncode == 0:
            print(f"  [PASS] {script_name} completed successfully in {elapsed:.2f}s")
            success_count += 1
        else:
            print(f"  [FAIL] {script_name} exited with code {res.returncode} - stopping (later steps depend on it)")
            break

    print("\n>>> Running unit tests...")
    subprocess.run([sys.executable, "-m", "unittest", "discover", "tests"], cwd=PROJECT_ROOT, env=env)

    total_time = time.time() - start_total
    print("\n" + "=" * 80)
    print(f"CALIBRATION PIPELINE SUMMARY: {success_count}/{len(SCRIPTS)} milestones passed in {total_time:.2f}s")
    print("Outputs: results/tvla_summary.json and results/calibration/")
    print("=" * 80)
    sys.exit(0 if success_count == len(SCRIPTS) else 1)


if __name__ == "__main__":
    main()
