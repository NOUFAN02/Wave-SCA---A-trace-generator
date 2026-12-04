"""
LEGACY: earlier full-window test of the device build (spc 15.584, single linear clock, short kernels). Superseded by scripts/timing/full_trace_model_v2.py.

Full-window match test on the identified device build (tiny-AES, gcc 7.2.1 -Os,
~15.58 samples/cycle). Re-founds the trace model on this build and evaluates it across
the WHOLE 15,000-sample measured window (AddRoundKey + round 1 + into round 2), not just
the S-box region, to see whether the correct build gives a full-trace match.

Run from the project root:  python scripts/full_trace_match.py [--spc 15.58]
"""
import argparse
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

KEY = np.frombuffer(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"), dtype=np.uint8)
DEVICE_ELF = os.path.join("target_firmware", "build", "tiny_aes_m0_device.elf")
FULL_WINDOW = (150, 14850)
N_TRAIN, N_TEST = 1000, 500


class ArrayCPA(CPAEngine):
    def __init__(self, arr):
        self._traces_mmap = arr
        self.traces_path = "mem"


def r2(p, y):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spc", type=float, default=15.584)
    ap.add_argument("--block", type=int, default=500)
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(5)
    lo, hi = FULL_WINDOW

    with open(PLAINTEXTS_PATH) as f:
        pts = np.array([list(bytes.fromhex(l.strip())) for l in f if l.strip()], dtype=np.uint8)
    traces = np.load(TRACES_PATH, mmap_mode="r")
    T = traces.shape[1]

    print(f"Emulating device build (gcc 7.2.1 -Os, {args.spc} samples/cycle)...")
    pipe = FirmwareAESPipeline(KEY, elf_path=DEVICE_ELF, samples_per_cycle=args.spc)
    first = pipe.run_trace_simulation(pts[0])
    n_instr = pipe.instructions_until_sample(pts[0], hi + 300)
    print(f"  full encryption {first['total_instructions']} instr / {first['total_cycles']} cycles; "
          f"window needs {n_instr} instr")
    idx_tr = np.sort(rng.choice(6000, N_TRAIN, replace=False))
    idx_te = np.arange(6000, 6000 + N_TEST)
    logs_tr = [pipe.run_trace_simulation(pts[i], n_instr)["execution_log"] for i in idx_tr]
    logs_te = [pipe.run_trace_simulation(pts[i], n_instr)["execution_log"] for i in idx_te]

    mean_tr = np.zeros(T); mean_te = np.zeros(T)
    for s in range(0, 6000, 1000):
        mean_tr += np.asarray(traces[s:s + 1000], np.float64).sum(0)
    mean_tr /= 6000
    for s in range(6000, 10000, 1000):
        mean_te += np.asarray(traces[s:s + 1000], np.float64).sum(0)
    mean_te /= 4000
    Ytr = np.asarray(traces[idx_tr], np.float64); Yte = np.asarray(traces[idx_te], np.float64)

    window = np.zeros(T, bool); window[lo:hi] = True
    fit_mask = window & ((np.arange(T) // args.block) % 2 == 0)
    hold = window & ~fit_mask
    print("Fitting trace model across the FULL window...")
    synth = InstructionTraceSynthesizer(T, ridge_alpha=1e-2).fit(
        logs_tr, Ytr, mean_tr, mean_fit_mask=fit_mask, data_fit_mask=fit_mask)

    pm = synth.predict_mean()
    P = np.stack([synth.predict_data(l) for l in logs_te])
    synth_te = pm[None] + P

    # region R^2 of the shared waveform on held-out samples
    def region_r2(a, b):
        m = hold.copy(); m[:a] = False; m[b:] = False
        return r2(pm[m], mean_te[m]) if m.sum() else float("nan")
    regions = {"AddRoundKey+pre (150-2150)": region_r2(150, 2150),
               "SubBytes (2150-6300)": region_r2(2150, 6300),
               "ShiftRows/MixColumns (6300-10500)": region_r2(6300, 10500),
               "round2 start (10500-14850)": region_r2(10500, 14850)}
    full_r2 = r2(pm[hold], mean_te[hold])
    per_trace_r = float(np.mean([np.corrcoef(synth_te[i][lo:hi], Yte[i][lo:hi])[0, 1] for i in range(N_TEST)]))

    # data leakage and CPA on synthetic full-window traces
    rho = []
    Pc = P - P.mean(0)
    Rc = (Yte - mean_tr) - (Yte - mean_tr).mean(0)
    col = (Pc * Rc).sum(0) / np.sqrt((Pc ** 2).sum(0) * (Rc ** 2).sum(0) + 1e-30)
    rho_sbox = [float(col[p]) for p in MEASURED_SBOX_PEAKS]
    noisy = synth_te + rng.normal(0, synth.noise_std, synth_te.shape)
    cpa = ArrayCPA(noisy[:, lo:hi].astype(np.float32)); model = SBoxOutputHW()
    rec = [cpa.run_cpa(pts[idx_te], b, model, sample_range=(0, hi - lo)) for b in range(16)]
    key = bytes(r["best_guess"] for r in rec)
    nbytes = sum(a == b for a, b in zip(key, KEY))

    print("\n=== FULL-WINDOW MATCH (held-out traces & samples) ===")
    print(f"Shared-waveform R^2 over full window: {full_r2:.3f}")
    for name, v in regions.items():
        print(f"   {name:<36}: R2 = {v:+.3f}")
    print(f"Per-trace synthetic-vs-real r (full window): {per_trace_r:.3f}")
    print(f"Data leakage rho at 16 S-box peaks: median {np.median(rho_sbox):.3f}, min {min(rho_sbox):.3f}")
    print(f"CPA on synthetic full-window traces: {nbytes}/16 key bytes recovered")
    print(f"\nFor comparison, the old gcc-12.2 -O2 / 21.25 build scored R2 = -2.16 outside the S-box window.")

    out = {"build": "tiny-AES gcc 7.2.1 -Os", "samples_per_cycle": args.spc,
           "full_window": list(FULL_WINDOW), "full_window_r2": full_r2, "region_r2": regions,
           "per_trace_r": per_trace_r, "rho_sbox_median": float(np.median(rho_sbox)),
           "cpa_bytes_recovered": int(nbytes)}
    with open(os.path.join(RESULTS_DIR, "full_trace_match.json"), "w") as f:
        json.dump(out, f, indent=2)

    x = np.arange(T)
    fig, ax = plt.subplots(2, 1, figsize=(15, 8))
    ax[0].plot(x[lo:hi], mean_te[lo:hi] * 1e3, "k", lw=0.5, label="Measured mean (held-out)")
    ax[0].plot(x[lo:hi], pm[lo:hi] * 1e3, "r", lw=0.5, alpha=0.8, label="Model (device build)")
    for r_ in (2150, 6300, 10500):
        ax[0].axvline(r_, color="grey", ls=":", lw=0.8)
    ax[0].set_title(f"Full-window match, device build gcc 7.2.1 -Os ({args.spc} samples/cycle), R2={full_r2:.3f}")
    ax[0].set_ylabel("mV"); ax[0].legend(loc="upper right"); ax[0].grid(alpha=.3)
    z0, z1 = 2200, 2900
    ax[1].plot(x[z0:z1], mean_te[z0:z1] * 1e3, "k", lw=1, label="Measured mean")
    ax[1].plot(x[z0:z1], pm[z0:z1] * 1e3, "r--", lw=1, label="Model")
    ax[1].set_title("Zoom (S-box region)"); ax[1].set_xlabel("Sample"); ax[1].set_ylabel("mV")
    ax[1].legend(loc="upper right"); ax[1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(RESULTS_DIR, "full_trace_match.png"), dpi=150); plt.close()
    print(f"Saved results/full_trace_match.json and results/full_trace_match.png ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
