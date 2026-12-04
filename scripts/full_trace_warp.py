"""
Full-trace match with PIECEWISE PER-STAGE timing anchoring.

A single anchor (first S-box at sample 2286) pins SubBytes but lets AddRoundKey and
MixColumns drift with distance from the anchor. Here each AES stage is anchored to its own
measured CPA landmarks: a monotonic cycle -> sample warp is built from the AddRoundKey,
S-box and MixColumns leak positions (denoised by a per-stage linear fit), so every stage
sits on its measured location before the pulse model is fitted.

Run from the project root:  python scripts/full_trace_warp.py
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
from framework.paths import TRACES_PATH, PLAINTEXTS_PATH, RESULTS_DIR
from framework.waveform.trace_synthesizer import InstructionTraceSynthesizer
from scripts.match_firmware_build import intermediates, measured_peaks, emulated_landmarks

KEY = np.frombuffer(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"), dtype=np.uint8)
DEVICE_ELF = os.path.join("target_firmware", "build", "tiny_aes_m0_device.elf")
FULL_WINDOW = (150, 14850)
N_TRAIN, N_TEST = 1000, 500
REGIONS = {"AddRoundKey (150-2150)": (150, 2150), "SubBytes (2150-6300)": (2150, 6300),
           "ShiftRows/MixColumns (6300-10500)": (6300, 10500), "round2 (10500-14850)": (10500, 14850)}


class ArrayCPA(CPAEngine):
    def __init__(self, arr):
        self._traces_mmap = arr
        self.traces_path = "mem"


def r2(p, y):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def build_warp(traces, T, n):
    """Monotonic cycle->sample warp from per-stage (denoised) AddRoundKey/S-box/MixColumns landmarks."""
    with open(PLAINTEXTS_PATH) as f:
        P = np.array([list(bytes.fromhex(l.strip())) for l in f if l.strip()], dtype=np.uint8)
    ark_v, sb_v, mc_v = intermediates(P)
    ark_meas = measured_peaks(ark_v, traces, (0, 2200), n)
    mc_meas = measured_peaks(mc_v, traces, (6300, T), n)
    ark_cyc, sb_cyc, mc_cyc, _, _ = emulated_landmarks(DEVICE_ELF, "g_buf", ark_v, sb_v, mc_v)

    stages = [([(ark_cyc[b], ark_meas[b]) for b in range(7, 16) if ark_cyc[b] is not None]),
              ([(sb_cyc[b], MEASURED_SBOX_PEAKS[b]) for b in range(16) if b in sb_cyc]),
              ([(mc_cyc[b], mc_meas[b]) for b in range(16) if mc_cyc[b] is not None])]
    cyc, smp = [], []
    for pts_ in stages:                       # denoise each stage with its own linear fit
        c = np.array([p[0] for p in pts_], float); s = np.array([p[1] for p in pts_], float)
        A = np.stack([np.ones(len(c)), c], 1)
        coef, *_ = np.linalg.lstsq(A, s, rcond=None)
        cyc += list(c); smp += list(A @ coef)
    order = np.argsort(cyc)
    cyc = np.array(cyc)[order]; smp = np.maximum.accumulate(np.array(smp)[order])  # monotonic
    return cyc, smp


def warp_logs(logs, anchor_cyc, anchor_smp):
    """Set each event's sample to the warped position (linear extrapolation beyond anchors)."""
    slope_lo = (anchor_smp[1] - anchor_smp[0]) / (anchor_cyc[1] - anchor_cyc[0])
    slope_hi = (anchor_smp[-1] - anchor_smp[-2]) / (anchor_cyc[-1] - anchor_cyc[-2])
    for log in logs:
        c = np.array([e["start_cycle"] for e in log], float)
        s = np.interp(c, anchor_cyc, anchor_smp)
        s = np.where(c < anchor_cyc[0], anchor_smp[0] + (c - anchor_cyc[0]) * slope_lo, s)
        s = np.where(c > anchor_cyc[-1], anchor_smp[-1] + (c - anchor_cyc[-1]) * slope_hi, s)
        for e, sv in zip(log, s):
            e["sample"] = float(sv)


def main():
    t0 = time.time()
    rng = np.random.default_rng(5)
    lo, hi = FULL_WINDOW
    with open(PLAINTEXTS_PATH) as f:
        pts = np.array([list(bytes.fromhex(l.strip())) for l in f if l.strip()], dtype=np.uint8)
    traces = np.load(TRACES_PATH, mmap_mode="r")
    T = traces.shape[1]

    print("Building per-stage timing warp from measured landmarks...")
    pipe = FirmwareAESPipeline(KEY, elf_path=DEVICE_ELF, samples_per_cycle=15.584)
    n_instr = pipe.instructions_until_sample(pts[0], hi + 400)
    anchor_cyc, anchor_smp = build_warp(traces, T, 3000)
    print(f"  {len(anchor_cyc)} landmark anchors, cycles {anchor_cyc[0]:.0f}-{anchor_cyc[-1]:.0f} "
          f"-> samples {anchor_smp[0]:.0f}-{anchor_smp[-1]:.0f}")

    idx_tr = np.sort(rng.choice(6000, N_TRAIN, replace=False)); idx_te = np.arange(6000, 6000 + N_TEST)
    logs_tr = [pipe.run_trace_simulation(pts[i], n_instr)["execution_log"] for i in idx_tr]
    logs_te = [pipe.run_trace_simulation(pts[i], n_instr)["execution_log"] for i in idx_te]
    warp_logs(logs_tr, anchor_cyc, anchor_smp)
    warp_logs(logs_te, anchor_cyc, anchor_smp)

    mean_tr = np.zeros(T); mean_te = np.zeros(T)
    for s in range(0, 6000, 1000):
        mean_tr += np.asarray(traces[s:s + 1000], np.float64).sum(0)
    mean_tr /= 6000
    for s in range(6000, 10000, 1000):
        mean_te += np.asarray(traces[s:s + 1000], np.float64).sum(0)
    mean_te /= 4000
    Ytr = np.asarray(traces[idx_tr], np.float64); Yte = np.asarray(traces[idx_te], np.float64)

    window = np.zeros(T, bool); window[lo:hi] = True
    fit_mask = window & ((np.arange(T) // 500) % 2 == 0); hold = window & ~fit_mask
    print("Fitting pulse model across the full window (warped timing)...")
    synth = InstructionTraceSynthesizer(T, ridge_alpha=1e-2).fit(
        logs_tr, Ytr, mean_tr, mean_fit_mask=fit_mask, data_fit_mask=fit_mask)
    pm = synth.predict_mean()
    P = np.stack([synth.predict_data(l) for l in logs_te]); synth_te = pm[None] + P

    def region_stats(a, b):
        m = hold.copy(); m[:a] = False; m[b:] = False
        rr = r2(pm[m], mean_te[m])
        pr = float(np.mean([np.corrcoef(synth_te[i][a:b], Yte[i][a:b])[0, 1] for i in range(N_TEST)]))
        return rr, pr

    print("\n=== PER-STAGE ANCHORED FULL-TRACE MATCH (held-out) ===")
    results = {}
    for name, (a, b) in REGIONS.items():
        rr, pr = region_stats(a, b)
        results[name] = {"r2": rr, "per_trace_r": pr}
        print(f"  {name:<36}: R2 = {rr:+.3f}   r = {pr:.3f}")
    full_r2 = r2(pm[hold], mean_te[hold])
    full_r = float(np.mean([np.corrcoef(synth_te[i][lo:hi], Yte[i][lo:hi])[0, 1] for i in range(N_TEST)]))
    print(f"  {'FULL WINDOW':<36}: R2 = {full_r2:+.3f}   r = {full_r:.3f}")
    print(f"  (was R2 +0.22 single-anchor global, +0.44 region-local)")

    rho_med = None
    Pc = P - P.mean(0); Rc = (Yte - mean_tr) - (Yte - mean_tr).mean(0)
    col = (Pc * Rc).sum(0) / np.sqrt((Pc ** 2).sum(0) * (Rc ** 2).sum(0) + 1e-30)
    rho_med = float(np.median([col[p] for p in MEASURED_SBOX_PEAKS]))
    noisy = synth_te + rng.normal(0, synth.noise_std, synth_te.shape)
    cpa = ArrayCPA(noisy[:, lo:hi].astype(np.float32)); model = SBoxOutputHW()
    rec = [cpa.run_cpa(pts[idx_te], bb, model, sample_range=(0, hi - lo)) for bb in range(16)]
    nbytes = sum(int(r["best_guess"]) == int(KEY[bb]) for bb, r in enumerate(rec))
    print(f"  Data leakage rho(med @ S-box) = {rho_med:.3f} | CPA on synthetic: {nbytes}/16 bytes")

    with open(os.path.join(RESULTS_DIR, "full_trace_warp.json"), "w") as f:
        json.dump({"regions": results, "full_window_r2": full_r2, "full_window_r": full_r,
                   "rho_sbox_median": rho_med, "cpa_bytes": int(nbytes),
                   "n_anchors": int(len(anchor_cyc))}, f, indent=2)

    x = np.arange(T)
    plt.figure(figsize=(15, 4.5))
    plt.plot(x[lo:hi], mean_te[lo:hi] * 1e3, "k", lw=0.5, label="Measured mean (held-out)")
    plt.plot(x[lo:hi], pm[lo:hi] * 1e3, "r", lw=0.5, alpha=0.8, label="Model (per-stage anchored)")
    for rr_ in (2150, 6300, 10500):
        plt.axvline(rr_, color="grey", ls=":", lw=0.8)
    plt.title(f"Per-stage anchored full-trace match (device build), full-window R2={full_r2:.3f}")
    plt.xlabel("Sample"); plt.ylabel("mV"); plt.legend(loc="upper right"); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(RESULTS_DIR, "full_trace_warp.png"), dpi=150); plt.close()
    print(f"\nSaved results/full_trace_warp.json and results/full_trace_warp.png ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
