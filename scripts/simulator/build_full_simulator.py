"""
Step 1: build the merged full-trace simulator (shared waveform + key leakage + noise).

  1. emulate the device build (tiny-AES, gcc 7.2.1 -Os) for training (traces 0-5999, random
     subset) and held-out (6000-6999) plaintexts; cache switching features;
  2. shared waveform: fit on the round-1 mean trace (as full_trace_model_v2);
  3. data leakage: fit per-trace pulse shapes on residuals (trace - mean) of training traces;
  4. noise: colour and level from training residuals after the data model;
  5. sanity check on held-out traces: per-trace R^2 of the data part, and generate example
     full 10-round traces.

Outputs: profiles/full_trace_simulator.npz, results/simulator/*.

Run from the project root:  python scripts/simulator/build_full_simulator.py [--ntrain 1500]
"""
import argparse
import json
import os
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from framework.firmware.firmware_aes_pipeline import FirmwareAESPipeline
from framework.paths import TRACES_PATH, PLAINTEXTS_PATH, RESULTS_DIR
from framework.waveform.full_trace_simulator import (FullTraceSimulator, base_switching, DATASET_OFFSET,
                                                      ROUND_PERIOD)

KEY = np.frombuffer(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"), dtype=np.uint8)
DEVICE_ELF = os.path.join("target_firmware", "build", "tiny_aes_m0_device.elf")
OUT_DIR = os.path.join(RESULTS_DIR, "simulator")
CACHE = os.path.join(OUT_DIR, "emulated_features.npz")
FIT_WIN = (10150, 24850)            # overview coordinates of the usable dataset window
TRAIN_POOL, TEST = 6000, np.arange(6000, 7000)


def load_plaintexts():
    with open(PLAINTEXTS_PATH) as f:
        return np.array([list(bytes.fromhex(l.strip())) for l in f if l.strip()], dtype=np.uint8)


def emulate(pipe, pts, idx):
    """Switching features (E,5) for each plaintext index; checks the instruction sequence is fixed."""
    out, ref = [], None
    for k, i in enumerate(idx):
        log = pipe.run_trace_simulation(pts[i], max_instructions=0)["execution_log"]
        sig = [e["address"] for e in log]
        if ref is None:
            ref, ref_log = sig, log
        elif sig != ref:
            raise RuntimeError(f"instruction sequence differs for plaintext {i} - timing not data-independent")
        out.append(base_switching(log).astype(np.float32))
        if (k + 1) % 250 == 0:
            print(f"    {k + 1}/{len(idx)}", flush=True)
    return np.stack(out), ref_log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ntrain", type=int, default=1500)
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    pts = load_plaintexts()
    traces = np.load(TRACES_PATH, mmap_mode="r")
    T = traces.shape[1]
    train_idx = np.sort(np.random.default_rng(11).choice(TRAIN_POOL, args.ntrain, replace=False))

    pipe = FirmwareAESPipeline(KEY, elf_path=DEVICE_ELF, samples_per_cycle=15.6)
    if os.path.exists(CACHE) and np.load(CACHE)["train_idx"].shape[0] == args.ntrain:
        c = np.load(CACHE)
        base_tr, base_te = c["train"], c["test"]
        ref_log = pipe.run_trace_simulation(pts[0], max_instructions=0)["execution_log"]
        print("Loaded cached emulator features.")
    else:
        print(f"Emulating {len(train_idx)} training + {len(TEST)} held-out encryptions (device build)...")
        base_tr, ref_log = emulate(pipe, pts, train_idx)
        base_te, _ = emulate(pipe, pts, TEST)
        np.savez(CACHE, train=base_tr, test=base_te, train_idx=train_idx, test_idx=TEST)
    sbox = pipe.sbox_addr
    first_sb = next(e["start_cycle"] for e in ref_log for m in e["mem_events"]
                    if m["access"] == "READ" and sbox <= m["address"] < sbox + 256)

    sim = FullTraceSimulator(ref_log, first_sb)
    lo, hi = FIT_WIN
    dlo, dhi = lo - DATASET_OFFSET, hi - DATASET_OFFSET

    # --- shared waveform from the training-pool mean
    mean = np.zeros(T)
    for s in range(0, TRAIN_POOL, 1000):
        mean += np.asarray(traces[s:s + 1000], np.float64).sum(0)
    mean /= TRAIN_POOL
    mean_ov = np.zeros(sim.n_total); mean_ov[DATASET_OFFSET:DATASET_OFFSET + T] = mean[:sim.n_total - DATASET_OFFSET]
    print("Fitting shared waveform (round-1 mean trace)...")
    sim.fit_shared(mean_ov, FIT_WIN)
    shared = sim.shared()

    # --- data leakage on per-trace residuals (training traces only)
    print(f"Fitting data-leakage kernels on {len(train_idx)} training traces...")
    R_tr = np.asarray(traces[train_idx, dlo:dhi], np.float64) - mean[dlo:dhi]
    fit_mask = np.ones(hi - lo, bool)
    sim.fit_data(base_tr.astype(np.float64), R_tr, fit_mask, lo, hi)

    # --- noise from training residuals after the data model
    res = np.stack([R_tr[i] - sim.data(base_tr[i].astype(np.float64), lo, hi) for i in range(300)])
    sim.fit_noise(res)
    print(f"  noise std {sim.noise_std * 1e3:.3f} mV")

    # --- held-out check: how much of the trace-to-trace variation does the data model explain?
    R_te = np.asarray(traces[TEST, dlo:dhi], np.float64) - mean[dlo:dhi]
    D_te = np.stack([sim.data(base_te[i].astype(np.float64), lo, hi) for i in range(len(TEST))])
    r2_data = float(1 - np.sum((R_te - D_te) ** 2) / np.sum(R_te ** 2))
    per_sample = 1 - np.sum((R_te - D_te) ** 2, 0) / np.sum(R_te ** 2, 0)
    print(f"  held-out: data model explains {r2_data * 100:.1f}% of trace-to-trace variance "
          f"(best sample {per_sample.max() * 100:.1f}%)")
    full_r2 = float(1 - np.sum((R_te + mean[dlo:dhi] - shared[lo:hi] - D_te) ** 2)
                    / np.sum((R_te + mean[dlo:dhi] - (R_te + mean[dlo:dhi]).mean()) ** 2))
    print(f"  held-out: complete prediction (shared + data, no noise) per-sample R^2 vs single traces = {full_r2:.3f}")

    # --- save simulator and example full 10-round traces
    prof = os.path.join("profiles", "full_trace_simulator.npz")
    sim.save(prof, {"created": time.strftime("%Y-%m-%d"), "firmware": DEVICE_ELF + " (tiny-AES, gcc 7.2.1 -Os)",
                    "spc": sim.spc, "fit_window_overview": FIT_WIN, "train_traces": int(len(train_idx)),
                    "heldout_data_r2": r2_data, "heldout_full_r2": full_r2})
    rng = np.random.default_rng(3)
    ex = np.stack([sim.synthesize(base_te[i].astype(np.float64), rng=rng, shared=shared) for i in range(3)])
    np.save(os.path.join(OUT_DIR, "example_full_traces.npy"), ex.astype(np.float32))

    overview = np.load(os.path.join("data", "overview_trace.npy"))
    fig, ax = plt.subplots(3, 1, figsize=(16, 10))
    ax[0].plot(overview, lw=0.2, color="k", label="measured overview"); ax[0].plot(ex[0], lw=0.2, alpha=0.6, label="synthetic (1 plaintext)")
    ax[0].set_title("Complete synthetic encryption (shared + key leakage + noise)"); ax[0].legend(loc="upper right")
    s0 = 12000 - DATASET_OFFSET + DATASET_OFFSET
    tr0 = np.asarray(traces[TEST[0]], float)
    xs = np.arange(12000, 13200)
    ax[1].plot(xs, tr0[xs - DATASET_OFFSET], lw=0.7, color="k", label=f"measured trace {TEST[0]}")
    ax[1].plot(xs, ex[0][xs], lw=0.7, label="synthetic, same plaintext")
    ax[1].set_title("Round-1 SubBytes, single traces (held-out plaintext)"); ax[1].legend(loc="upper right", fontsize=8)
    ax[2].plot(np.arange(dlo, dhi) + DATASET_OFFSET, per_sample, lw=0.5)
    ax[2].set_title("Held-out: fraction of trace-to-trace variance explained by the data model, per sample")
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "full_simulator.png"), dpi=90)

    with open(os.path.join(OUT_DIR, "full_simulator.json"), "w") as f:
        json.dump({"train_traces": int(len(train_idx)), "heldout_traces": [int(TEST[0]), int(TEST[-1])],
                   "noise_std": sim.noise_std, "heldout_data_variance_explained": r2_data,
                   "heldout_best_sample_variance_explained": float(per_sample.max()),
                   "heldout_full_r2_single_traces": full_r2, "spc": sim.spc,
                   "seconds": time.time() - t0}, f, indent=2)
    print(f"Saved {prof} and results/simulator/ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
