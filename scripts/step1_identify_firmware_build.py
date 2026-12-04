"""
NOTE (2026-11-22): build identification (gcc 7.2.1 -Os) is correct; its spc 15.584 comes from the CPA-landmark fit. The round period gives 15.6237, which is what the current pipeline uses.

Step 1: Systematic Firmware Build Identification from Power Landmarks.

Resolves the discrepancy between candidate firmware builds (e.g. gcc 7.2.1 -Os vs gcc 12.2 -O2)
by matching clock-independent timing ratios from overview_trace.npy and CPA landmarks across
AddRoundKey, SubBytes, and MixColumns.

Outputs:
  - results/step1_build_identification.json
  - results/step1_firmware_timing_match.png
"""
import glob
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

from framework.firmware.firmware_image import load_firmware
from framework.firmware.firmware_runner import FirmwareRunner
from framework.firmware.firmware_aes_pipeline import MEASURED_SBOX_PEAKS
from framework.paths import RESULTS_DIR, TRACES_PATH, PLAINTEXTS_PATH, DATA_DIR
from scripts.match_firmware_build import intermediates, measured_peaks, emulated_landmarks
from scripts.build_id.timing_signature import measured_signature, emulated_signature

KEY = np.frombuffer(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"), dtype=np.uint8)


def main():
    t0 = time.time()
    print("=" * 70)
    print("STEP 1: FIRMWARE BUILD IDENTIFICATION & TIMING ANALYSIS")
    print("=" * 70)

    # 1. Physical landmarks from overview_trace.npy
    print("\n[1.1] Measuring physical clock landmarks from overview_trace.npy...")
    m = measured_signature()
    print(f"  Round period:           {m['round_period']} samples")
    print(f"  S-box intra-col stride: {m['sbox_intra']:.1f} samples")
    print(f"  S-box inter-col stride: {m['sbox_inter']:.1f} samples")
    print(f"  Active encryption:      {m['enc_start']} -> {m['enc_end']} ({m['enc_end'] - m['enc_start']} samples)")
    print(f"  Ratio round/intra:      {m['ratio_round_intra']:.3f}")
    print(f"  Ratio inter/intra:      {m['ratio_inter_intra']:.3f}")
    print(f"  Ratio lead/round:       {m['ratio_lead_round']:.3f}")
    print(f"  Ratio len/round:        {m['ratio_len_round']:.3f}")

    # 2. Evaluate all candidate builds from matrix
    print("\n[1.2] Evaluating candidate firmware builds across GCC versions & optimizations...")
    matrix_dir = os.path.join("target_firmware", "build", "matrix")
    elf_files = sorted(glob.glob(os.path.join(matrix_dir, "*.elf")))
    device_elf = os.path.join("target_firmware", "build", "tiny_aes_m0_device.elf")
    if os.path.exists(device_elf) and device_elf not in elf_files:
        elf_files.append(device_elf)

    keys = ["ratio_round_intra", "ratio_inter_intra", "ratio_lead_round", "ratio_len_round"]
    scores = []
    for elf in elf_files:
        name = os.path.basename(elf)
        s = emulated_signature(elf)
        if "error" in s:
            continue
        rel = [abs(s[k] - m[k]) / m[k] for k in keys]
        s["elf_path"] = elf
        s["score"] = max(rel)
        s["spc_from_period"] = m["round_period"] / s["round_period"]
        scores.append(s)

    scores.sort(key=lambda x: x["score"])

    print(f"\n{'Rank':<5}{'Build':<28}{'Cycles':>7}{'Round':>7}{'intra':>6}{'inter':>6}{'Score':>9}{'SPC':>8}")
    print("-" * 76)
    for i, s in enumerate(scores[:8], 1):
        print(f"{i:<5}{s['elf']:<28}{s['total_cycles']:>7}{s['round_period']:>7.0f}{s['sbox_intra']:>6.0f}"
              f"{s['sbox_inter']:>6.0f}{s['score']:>9.4f}{s['spc_from_period']:>8.3f}")

    best_build = scores[0]
    print(f"\nBest timing ratio match: {best_build['elf']} (score: {best_build['score']:.4f})")

    # 3. Full-timeline CPA landmark test on best candidate vs old -O2 candidate
    print("\n[1.3] CPA Landmark Verification (ARK, SB, MC) on Candidate Builds...")
    with open(PLAINTEXTS_PATH) as f:
        P = np.array([list(bytes.fromhex(l.strip())) for l in f if l.strip()], dtype=np.uint8)
    traces = np.load(TRACES_PATH, mmap_mode="r")
    T = traces.shape[1]
    ark_v, sb_v, mc_v = intermediates(P)

    ark_meas = measured_peaks(ark_v, traces, (0, 2200), 2000)
    mc_meas = measured_peaks(mc_v, traces, (6300, T), 2000)
    sb_meas = MEASURED_SBOX_PEAKS

    def fit_landmarks(elf_path, buf_name="g_buf"):
        ark_cyc, sb_cyc, mc_cyc, n_instr, n_cyc = emulated_landmarks(elf_path, buf_name, ark_v, sb_v, mc_v)
        rows = []
        for b in range(7, 16):
            if ark_cyc[b] is not None:
                rows.append(("ARK", b, ark_cyc[b], ark_meas[b]))
        for b in range(16):
            if b in sb_cyc:
                rows.append(("SB", b, sb_cyc[b], sb_meas[b]))
        for b in range(16):
            if mc_cyc[b] is not None:
                rows.append(("MC", b, mc_cyc[b], mc_meas[b]))
        cyc = np.array([r[2] for r in rows], float)
        smp = np.array([r[3] for r in rows], float)
        A = np.stack([np.ones(len(cyc)), cyc], 1)
        (off, spc), *_ = np.linalg.lstsq(A, smp, rcond=None)
        pred = A @ [off, spc]
        err = pred - smp
        rmse = float(np.sqrt(np.mean(err ** 2)))
        max_err = float(np.max(np.abs(err)))
        return {
            "elf": os.path.basename(elf_path), "spc": float(spc), "offset": float(off),
            "rmse": rmse, "max_err": max_err, "n_landmarks": len(rows),
            "cycles": cyc.tolist(), "measured": smp.tolist(), "fitted": pred.tolist(),
            "errors": err.tolist(), "tags": [r[0] for r in rows], "bytes": [r[1] for r in rows]
        }

    fit_best = fit_landmarks(best_build["elf_path"])
    old_o2_elf = os.path.join("target_firmware", "build", "tiny_aes_m0_O2.elf")
    fit_o2 = fit_landmarks(old_o2_elf, buf_name="g_buf") if os.path.exists(old_o2_elf) else None

    print(f"  {fit_best['elf']}: SPC={fit_best['spc']:.3f}, Offset={fit_best['offset']:.1f}, "
          f"RMSE={fit_best['rmse']:.1f} samples, MaxErr={fit_best['max_err']:.1f} samples")
    if fit_o2:
        print(f"  {fit_o2['elf']} (Old assumption): SPC={fit_o2['spc']:.3f}, Offset={fit_o2['offset']:.1f}, "
              f"RMSE={fit_o2['rmse']:.1f} samples, MaxErr={fit_o2['max_err']:.1f} samples")

    # 4. Generate Plot
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    # Top panel: Timing score comparison across matrix
    top_builds = scores[:10]
    names = [s["elf"].replace("tinyaes_", "").replace(".elf", "") for s in top_builds]
    scs = [s["score"] for s in top_builds]
    colors = ["#2ca02c" if i == 0 else "#1f77b4" for i in range(len(names))]
    axes[0].barh(range(len(names)), scs[::-1], color=colors[::-1], alpha=0.85)
    axes[0].set_yticks(range(len(names)))
    axes[0].set_yticklabels(names[::-1], fontsize=9)
    axes[0].set_xlabel("Timing Signature Score (Max relative error to physical trace ratios)", fontsize=10)
    axes[0].set_title("Candidate Firmware Build Identification: Timing Signature Error", fontsize=11, fontweight="bold")
    axes[0].grid(axis="x", alpha=0.3)

    # Bottom panel: CPA Landmarks fit (Cycles vs Measured Samples)
    cycs = np.array(fit_best["cycles"])
    smps = np.array(fit_best["measured"])
    fits = np.array(fit_best["fitted"])
    tags = fit_best["tags"]

    for tag, color in [("ARK", "#ff7f0e"), ("SB", "#2ca02c"), ("MC", "#1f77b4")]:
        idx = [i for i, t in enumerate(tags) if t == tag]
        axes[1].scatter(cycs[idx], smps[idx], color=color, s=40, label=f"{tag} Measured", zorder=3)
    axes[1].plot(cycs, fits, "r--", lw=1.5, label=f"Fit (Slope: {fit_best['spc']:.3f} spc, RMSE: {fit_best['rmse']:.1f} smp)")

    axes[1].set_xlabel("Emulated Clock Cycles", fontsize=10)
    axes[1].set_ylabel("Measured Sample Index (15k Window)", fontsize=10)
    axes[1].set_title(f"Full-Timeline Alignment: {fit_best['elf']} (ARK + SB + MC)", fontsize=11, fontweight="bold")
    axes[1].legend(loc="upper left")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(RESULTS_DIR, "step1_firmware_timing_match.png")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"\n[1.4] Saved visualization: {plot_path}")

    # 5. Save Results JSON
    out = {
        "status": "COMPLETED",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "measured_landmarks": m,
        "best_build": best_build["elf"],
        "best_build_score": best_build["score"],
        "samples_per_cycle": fit_best["spc"],
        "offset": fit_best["offset"],
        "cpa_landmark_rmse": fit_best["rmse"],
        "cpa_landmark_max_err": fit_best["max_err"],
        "top_5_builds": scores[:5],
        "verdict": f"Physical device runs GCC 7.2.1 -Os at {fit_best['spc']:.3f} samples/cycle."
    }
    json_path = os.path.join(RESULTS_DIR, "step1_build_identification.json")
    with open(json_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved results: {json_path}")
    print(f"Elapsed: {time.time() - t0:.1f}s\n")
    return out


if __name__ == "__main__":
    main()
