import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Path setup ──────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

from framework.cpa.tvla import TVLAEngine
from framework.paths import CALIBRATION_RESULTS_DIR

def main():
    print("=" * 70)
    print("Phase 1 Milestone 7: ISO/IEC 17825 TVLA Conformance Assessment")
    print("=" * 70)

    code = """
    // AES Round 1 SubBytes Loop Snippet
    ldrb r1, [r0, #0]
    ldrb r2, [r3, #0]
    eors r1, r2
    ldrb r2, [r4, r1]
    strb r2, [r0, #0]
    """

    print("Running instruction-level fixed-vs-random TVLA simulation (N=50 fixed, N=50 random)...")
    t_vals, summary, fixed_mat, random_mat = TVLAEngine.run_simulated_fixed_vs_random_tvla(
        assembly_code=code,
        n_traces=50,
        samples_per_cycle=31.0,
        noise_std=0.001
    )

    print(f"TVLA Assessment Status: {'LEAKING (Fails ISO 17825)' if summary['is_leaking'] else 'PASS'}")
    print(f"Max |t|-statistic: {summary['max_abs_t']:.2f} (Threshold: {summary['threshold']})")
    print(f"Peak Leaking Sample: {summary['max_leaking_sample']}")
    print(f"Total Leaking Samples: {summary['num_leaking_samples']} ({summary['percentage_leaking']:.1f}%)")

    # Save summary
    os.makedirs(CALIBRATION_RESULTS_DIR, exist_ok=True)
    json_path = os.path.join("results", "tvla_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=4)
    print(f"Saved summary JSON to: {json_path}")

    # Generate Figure
    fig, ax = plt.subplots(figsize=(12, 5))
    samples = np.arange(len(t_vals))
    ax.plot(samples, t_vals, color="#1e3a8a", linewidth=1.2, label="Welch's t-statistic")
    ax.axhline(4.5, color="red", linestyle="--", linewidth=1.2, label="ISO/IEC 17825 Threshold (+4.5)")
    ax.axhline(-4.5, color="red", linestyle="--", linewidth=1.2, label="ISO/IEC 17825 Threshold (-4.5)")
    ax.axhline(0, color="gray", linestyle=":", alpha=0.6)
    
    # Highlight peak
    max_idx = summary['max_leaking_sample']
    ax.scatter([max_idx], [t_vals[max_idx]], color="red", s=60, zorder=5, label=f"Peak |t| = {summary['max_abs_t']:.2f}")

    ax.set_title("ISO/IEC 17825 TVLA Conformance: Welch's t-Test Profile across Execution Samples", fontsize=12, fontweight="bold")
    ax.set_xlabel("Time Sample Index", fontsize=10)
    ax.set_ylabel("Welch's t-Statistic", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right")

    fig_path = os.path.join(CALIBRATION_RESULTS_DIR, "tvla_t_statistic.png")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"Saved TVLA plot to: {fig_path}")

if __name__ == "__main__":
    main()

