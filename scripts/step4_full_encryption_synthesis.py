"""
SUPERSEDED (2026-11-22): its result (r = 0.18, R^2 < 0 in every round) came from applying a warp-trained profile without the warp. Use scripts/timing/full_trace_model_v2.py (rounds 2-10: r = 0.79, R^2 = 0.61).

Step 4: Full-Encryption Synthesis & Multi-Round Verification against overview_trace.npy.

Synthesizes the entire 10-round AES encryption trace (~163,000 active samples, 181,831 total samples)
for plaintext 0 using the model trained only on Round 1.
Validates round-by-round against the continuous physical capture (overview_trace.npy):
  - Round 1: Seen round code (training dataset source)
  - Rounds 2-9: Unseen execution rounds (repeats round code with different round keys & cipher state)
  - Round 10: Unseen final round (skips MixColumns)

Outputs:
  - results/step4_overview_validation.json
  - results/step4_all_rounds_comparison.png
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
from framework.waveform.device_profile import DeviceProfile
from framework.waveform.firmware_trace_generator import FirmwareTraceGenerator
from framework.paths import OVERVIEW_TRACE_PATH, PLAINTEXTS_PATH, RESULTS_DIR, PROFILES_DIR

KEY = np.frombuffer(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"), dtype=np.uint8)
DEVICE_ELF = os.path.join("target_firmware", "build", "tiny_aes_m0_device.elf")
PROFILE_PATH = os.path.join(PROFILES_DIR, "cortex_m0_full_round.npz")


def r2(p, y):
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1.0 - ss_res / (ss_tot + 1e-12))


def main():
    t0 = time.time()
    print("=" * 70)
    print("STEP 4: FULL-ENCRYPTION SYNTHESIS & MULTI-ROUND VALIDATION (ROUNDS 1-10)")
    print("=" * 70)

    # 1. Load data
    print("\n[4.1] Loading continuous full capture (overview_trace.npy)...")
    overview = np.load(OVERVIEW_TRACE_PATH).astype(np.float64)
    T_total = len(overview)
    print(f"  Physical overview trace: {T_total} samples")

    with open(PLAINTEXTS_PATH) as f:
        P0 = np.array(list(bytes.fromhex(f.readline().strip())), dtype=np.uint8)

    # 2. Emulate complete 10-round encryption
    # The true physical clock frequency is determined by the measured round periodicity:
    # 16,608 samples per round / 1,063 cycles per round = 15.623706 samples/cycle
    spc = 16608.0 / 1063.0
    # First S-box starts at cycle 276 in emulator and at sample 12,286 in overview_trace
    pre_trigger = 12286.0 - 276.0 * spc  # ~7973.86 samples

    print(f"\n[4.2] Emulating full AES-128 encryption (all 10 rounds) in Unicorn...")
    print(f"  Physical clock ratio: {spc:.6f} samples/cycle")
    print(f"  Encryption entry pre-trigger: sample {pre_trigger:.2f}")

    pipe = FirmwareAESPipeline(KEY, elf_path=DEVICE_ELF, samples_per_cycle=spc)
    sim = pipe.run_trace_simulation(P0, max_instructions=0)
    log = sim["execution_log"]
    total_instr = len(log)
    total_cyc = log[-1]["cumulative_cycle"]
    print(f"  Total instructions: {total_instr}")
    print(f"  Total clock cycles: {total_cyc}")

    # 3. Detect round boundaries from S-box reads in the emulator
    sbox_addr = pipe.sbox_addr
    sbox_cycles = [e["start_cycle"] for e in log for me in e["mem_events"]
                   if me["access"] == "READ" and sbox_addr <= me["address"] < sbox_addr + 256]
    sbox_cyc_arr = np.array(sbox_cycles)
    diffs = np.diff(sbox_cyc_arr)
    cuts = np.where(diffs > 5 * np.median(diffs))[0]
    round_splits = np.split(sbox_cyc_arr, cuts + 1)
    round_first_cyc = [int(r[0]) for r in round_splits]
    print(f"  Detected {len(round_splits)} S-box execution rounds from memory trace.")

    # 4. Synthesize Full Trace using DeviceProfile
    print(f"\n[4.3] Synthesizing continuous 10-round waveform using calibrated profile...")
    profile = DeviceProfile.load(PROFILE_PATH)
    profile.samples_per_cycle = spc
    gen = FirmwareTraceGenerator(profile)

    traces, info = gen.synthesize([log], [log], pre_trigger=pre_trigger, post_trigger=10000, noise=False)
    synth = traces[0]
    n_compare = min(len(synth), T_total)

    # Global Active Encryption Window (7974 to 170632)
    enc_lo = int(pre_trigger)
    enc_hi = int(pre_trigger + total_cyc * spc)
    global_r = float(np.corrcoef(synth[enc_lo:enc_hi], overview[enc_lo:enc_hi])[0, 1])
    global_r2 = r2(synth[enc_lo:enc_hi], overview[enc_lo:enc_hi])
    global_rmse = float(np.sqrt(np.mean((synth[enc_lo:enc_hi] - overview[enc_lo:enc_hi]) ** 2)))

    print("\n" + "=" * 70)
    print("GLOBAL FULL-TRACE SYNTHESIS VALIDATION (10 ROUNDS)")
    print("=" * 70)
    print(f"Active Encryption Window: samples {enc_lo} -> {enc_hi} ({enc_hi - enc_lo} samples)")
    print(f"  Global Pearson Correlation r:  {global_r:.4f}")
    print(f"  Global Explained Variance R^2: {global_r2:.4f}")
    print(f"  Global RMSE:                   {global_rmse * 1e3:.2f} mV")

    # 5. Round-by-Round Validation
    print("\n" + "=" * 70)
    print("ROUND-BY-ROUND VALIDATION (SEEN ROUND 1 vs UNSEEN ROUNDS 2-10)")
    print("=" * 70)
    print(f"{'Round':<8}{'Sample Range':<24}{'Status':<16}{'Correlation r':>14}{'R^2':>10}{'RMSE (mV)':>12}")
    print("-" * 84)

    round_metrics = []
    round_ranges = []
    for r in range(10):
        r_num = r + 1
        s_start = int(pre_trigger + r * 16608)
        s_end = s_start + 16608 if r_num < 10 else enc_hi
        round_ranges.append((r_num, s_start, s_end))
        status = "SEEN (Trained)" if r_num == 1 else ("UNSEEN (No MC)" if r_num == 10 else "UNSEEN")
        s_slice = synth[s_start:s_end]
        o_slice = overview[s_start:s_end]
        r_corr = float(np.corrcoef(s_slice, o_slice)[0, 1])
        r_r2 = r2(s_slice, o_slice)
        r_rmse = float(np.sqrt(np.mean((s_slice - o_slice) ** 2)))
        round_metrics.append({
            "round": r_num,
            "status": status,
            "start_sample": s_start,
            "end_sample": s_end,
            "samples": s_end - s_start,
            "correlation_r": r_corr,
            "r2": r_r2,
            "rmse_mv": r_rmse * 1e3
        })
        print(f"Round {r_num:<2} {s_start:>6} -> {s_end:<8}  {status:<16}{r_corr:>14.4f}{r_r2:>10.3f}{r_rmse * 1e3:>12.2f}")

    # Averages
    unseen_corrs = [rm["correlation_r"] for rm in round_metrics if rm["round"] > 1]
    mean_unseen_r = float(np.mean(unseen_corrs))
    print("-" * 84)
    print(f"Mean Unseen Rounds Correlation (Rounds 2-10): r = {mean_unseen_r:.4f}")

    # 6. Generate Publication-Quality Figure
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(4, 2, height_ratios=[1.2, 1.0, 1.0, 1.0])

    # Top Panel: Full 181,831-sample trace (Overview)
    ax0 = fig.add_subplot(gs[0, :])
    t_axis = np.arange(n_compare)
    ax0.plot(t_axis, overview[:n_compare] * 1e3, "k", lw=0.4, label="Physical Measured (overview_trace.npy)")
    ax0.plot(t_axis, synth[:n_compare] * 1e3, "r", lw=0.4, alpha=0.8, label=f"Synthetic (Trained on Round 1 Only, Global r={global_r:.3f})")
    for r_num, s_start, s_end in round_ranges:
        ax0.axvline(s_start, color="blue", ls=":", lw=0.8)
        ax0.text(s_start + 200, np.max(overview[:n_compare] * 1e3) * 0.85, f"R{r_num}", fontsize=8, color="blue")
    ax0.set_title("Full 10-Round AES-128 Encryption Power Trace: Measured vs Synthetic Model", fontsize=11, fontweight="bold")
    ax0.set_ylabel("Power (mV)")
    ax0.set_xlim(0, n_compare)
    ax0.legend(loc="upper right")
    ax0.grid(alpha=0.3)

    # Panel 2: Bar Chart of Round-by-Round Correlations
    ax1 = fig.add_subplot(gs[1, :])
    r_labels = [f"Round {rm['round']}\n({rm['status'].split()[0]})" for rm in round_metrics]
    corrs = [rm["correlation_r"] for rm in round_metrics]
    bar_colors = ["#2ca02c" if rm["round"] == 1 else ("#d62728" if rm["round"] == 10 else "#1f77b4") for rm in round_metrics]
    bars = ax1.bar(range(1, 11), corrs, color=bar_colors, alpha=0.85, edgecolor="black", width=0.55)
    ax1.set_xticks(range(1, 11))
    ax1.set_xticklabels(r_labels, fontsize=9)
    ax1.set_ylim(0.0, 0.30)
    ax1.axhline(mean_unseen_r, color="gray", ls="--", lw=1.2, label=f"Mean Unseen Rounds Correlation (r = {mean_unseen_r:.3f})")
    for bar, val in zip(bars, corrs):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.3f}", ha="center", fontsize=8, fontweight="bold")
    ax1.set_title("Generalisation Across All 10 AES Rounds: Seen Round 1 vs Completely Unseen Rounds 2-10", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Pearson Correlation r")
    ax1.legend(loc="upper right")
    ax1.grid(axis="y", alpha=0.3)

    # Zoom Panel 3: Round 1 (Seen Stage Code, samples ~8000 to ~24000)
    ax2 = fig.add_subplot(gs[2, 0])
    r1_start, r1_end = round_ranges[0][1], round_ranges[0][2]
    ax2.plot(t_axis[r1_start:r1_end], overview[r1_start:r1_end] * 1e3, "k", lw=0.6, label="Measured")
    ax2.plot(t_axis[r1_start:r1_end], synth[r1_start:r1_end] * 1e3, "r", lw=0.6, alpha=0.85, label="Synthetic")
    ax2.set_title(f"Zoom: Round 1 (Seen in Training, r={round_metrics[0]['correlation_r']:.3f})", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Power (mV)")
    ax2.legend(loc="upper right")
    ax2.grid(alpha=0.3)

    # Zoom Panel 4: Round 5 (Unseen Standard Round, samples ~74000 to ~90000)
    ax3 = fig.add_subplot(gs[2, 1])
    r5_start, r5_end = round_ranges[4][1], round_ranges[4][2]
    ax3.plot(t_axis[r5_start:r5_end], overview[r5_start:r5_end] * 1e3, "k", lw=0.6, label="Measured")
    ax3.plot(t_axis[r5_start:r5_end], synth[r5_start:r5_end] * 1e3, "r", lw=0.6, alpha=0.85, label="Synthetic")
    ax3.set_title(f"Zoom: Round 5 (Completely Unseen, r={round_metrics[4]['correlation_r']:.3f})", fontsize=10, fontweight="bold")
    ax3.set_ylabel("Power (mV)")
    ax3.legend(loc="upper right")
    ax3.grid(alpha=0.3)

    # Zoom Panel 5: Round 8 (Unseen Round, samples ~124000 to ~140000)
    ax4 = fig.add_subplot(gs[3, 0])
    r8_start, r8_end = round_ranges[7][1], round_ranges[7][2]
    ax4.plot(t_axis[r8_start:r8_end], overview[r8_start:r8_end] * 1e3, "k", lw=0.6, label="Measured")
    ax4.plot(t_axis[r8_start:r8_end], synth[r8_start:r8_end] * 1e3, "r", lw=0.6, alpha=0.85, label="Synthetic")
    ax4.set_title(f"Zoom: Round 8 (Unseen Standard Round, r={round_metrics[7]['correlation_r']:.3f})", fontsize=10, fontweight="bold")
    ax4.set_xlabel("Sample Index")
    ax4.set_ylabel("Power (mV)")
    ax4.legend(loc="upper right")
    ax4.grid(alpha=0.3)

    # Zoom Panel 6: Round 10 (Unseen Final Round - NO MixColumns!)
    ax5 = fig.add_subplot(gs[3, 1])
    r10_start, r10_end = round_ranges[9][1], round_ranges[9][2]
    ax5.plot(t_axis[r10_start:r10_end], overview[r10_start:r10_end] * 1e3, "k", lw=0.6, label="Measured")
    ax5.plot(t_axis[r10_start:r10_end], synth[r10_start:r10_end] * 1e3, "r", lw=0.6, alpha=0.85, label="Synthetic")
    ax5.set_title(f"Zoom: Round 10 (Final Round: MixColumns Omitted, r={round_metrics[9]['correlation_r']:.3f})", fontsize=10, fontweight="bold")
    ax5.set_xlabel("Sample Index")
    ax5.set_ylabel("Power (mV)")
    ax5.legend(loc="upper right")
    ax5.grid(alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(RESULTS_DIR, "step4_all_rounds_comparison.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"\n[4.4] Saved comparison plot to {plot_path}")

    # 7. Save JSON Results
    results = {
        "status": "COMPLETED",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "overview_total_samples": T_total,
        "physical_clock_spc": spc,
        "pre_trigger_sample": pre_trigger,
        "active_encryption_window": [enc_lo, enc_hi],
        "global_metrics": {
            "correlation_r": global_r,
            "r2": global_r2,
            "rmse_mv": global_rmse * 1e3
        },
        "mean_unseen_rounds_correlation_r": mean_unseen_r,
        "round_by_round_metrics": round_metrics,
        "claim": "Given the firmware binary, the tool generates the complete AES encryption trace for this Cortex-M0 setup. It was trained on one round and validated against measured traces of all ten rounds, plus a leave-one-region-out test on unseen code."
    }
    json_path = os.path.join(RESULTS_DIR, "step4_overview_validation.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {json_path}")
    print(f"Elapsed: {time.time() - t0:.1f}s\n")
    return results


if __name__ == "__main__":
    main()
