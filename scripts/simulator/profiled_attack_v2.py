"""
Profiled (template) attack with the CURRENT simulator (gcc 7.2.1 -Os device build, v2 leakage
model). Replaces scripts/profiled_attack.py, which used the superseded -O2 device profile.

Question: from the SAME small budget of real traces, does fitting the simulator and generating
synthetic profiling traces beat using those few real traces directly, and approach a large real
profiling set?

Three profiling sources, one common attack set (held-out real traces 6000-...):
  real-full    : many real profiling traces (templates from them)
  real-budget  : only B real traces (templates from them)
  synthetic    : fit the v2 leakage model on those SAME B real traces, then generate N_syn
                 labelled synthetic profiling traces (new random plaintexts) and template them
Metric: guessing entropy (mean rank of the true key byte) vs number of attack traces, averaged
over the 16 bytes, and traces-to-recover (GE -> 1).

Attack machinery (SNR POIs, pooled-covariance HW templates on mean-centred traces, guessing
entropy) is reused from scripts/profiled_attack.py. Only trace synthesis is new.

Run from the project root (emulates B + N_syn plaintexts; ~10 min for the defaults):
    python -u scripts/simulator/profiled_attack_v2.py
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

from framework.firmware.firmware_aes_pipeline import FirmwareAESPipeline, MEASURED_SBOX_PEAKS
from framework.models.aes import SBOX, HW_LUT
from framework.paths import TRACES_PATH, PLAINTEXTS_PATH, RESULTS_DIR
from framework.waveform.full_trace_simulator import FullTraceSimulator, DATASET_OFFSET
from framework.waveform.data_leakage_model import DataLeakageModel, switching_features
from scripts.profiled_attack import (snr_poi, templates, guessing_entropy, N_ATTACK_GRID)

KEY = np.frombuffer(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"), dtype=np.uint8)
DEVICE_ELF = os.path.join("target_firmware", "build", "tiny_aes_m0_device.elf")
WIN_DATASET = (2000, 6500)                       # SubBytes region (dataset coords)
FIT_WIN = (10150, 24850)
LEAK_LAGS = (-90, 130)
OUT_DIR = os.path.join(RESULTS_DIR, "simulator")


def emulate_features(pipe, pts, idx):
    return np.stack([switching_features(pipe.run_trace_simulation(pts[i], max_instructions=0)["execution_log"])
                     for i in idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=int, default=500, help="real-trace budget (simulator fit + real-budget templates)")
    ap.add_argument("--nsyn", type=int, default=2500, help="synthetic profiling traces")
    ap.add_argument("--realfull", type=int, default=4000, help="real-full profiling traces")
    ap.add_argument("--attack-pool", type=int, default=1000, help="held-out real traces for the attack")
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(1)
    lo, hi = WIN_DATASET

    with open(PLAINTEXTS_PATH) as f:
        pts = np.array([list(bytes.fromhex(l.strip())) for l in f if l.strip()], dtype=np.uint8)
    measured = np.load(TRACES_PATH, mmap_mode="r")
    T = measured.shape[1]

    pipe = FirmwareAESPipeline(KEY, elf_path=DEVICE_ELF, samples_per_cycle=15.6)
    ref_log = pipe.run_trace_simulation(pts[0], max_instructions=0)["execution_log"]
    sbox = pipe.sbox_addr
    first_sb = next(e["start_cycle"] for e in ref_log for m in e["mem_events"]
                    if m["access"] == "READ" and sbox <= m["address"] < sbox + 256)
    sim = FullTraceSimulator(ref_log, first_sb)
    flo, fhi = FIT_WIN
    dlo, dhi = flo - DATASET_OFFSET, fhi - DATASET_OFFSET

    # index pools
    budget_idx = np.sort(rng.choice(6000, args.b, replace=False))
    realfull_idx = np.sort(rng.choice(6000, args.realfull, replace=False))
    attack_idx = np.arange(6000, 6000 + args.attack_pool)
    cache_path = os.path.join(OUT_DIR, f"profiled_attack_v2_cache_b{args.b}_n{args.nsyn}.npz")

    if os.path.exists(cache_path):
        print(f"[1-2/4] Loading cached synthetic profiling traces ({os.path.basename(cache_path)})...", flush=True)
        cc = np.load(cache_path)
        syn, syn_pts, budget_idx, realfull_idx = cc["syn"], cc["syn_pts"], cc["budget_idx"], cc["realfull_idx"]
        return run_attack(args, pts, measured, syn, syn_pts, budget_idx, realfull_idx, attack_idx, lo, hi, t0)

    # ---- fit the v2 leakage model on the B-trace budget --------------------------------
    print(f"[1/4] Fitting the simulator on {args.b} real traces...", flush=True)
    mean_full = np.zeros(T)
    for s in range(0, 6000, 1000):
        mean_full += np.asarray(measured[s:s + 1000], np.float64).sum(0)
    mean_full /= 6000
    mean_ov = np.zeros(sim.n_total); mean_ov[DATASET_OFFSET:DATASET_OFFSET + T] = mean_full[:sim.n_total - DATASET_OFFSET]
    sim.fit_shared(mean_ov, FIT_WIN)
    shared = sim.shared()
    Xb = emulate_features(pipe, pts, budget_idx)
    fmean = Xb.mean(0)
    Db = (Xb - fmean).astype(np.float64)
    Yb = np.asarray(measured[budget_idx, dlo:dhi], np.float64) - mean_full[dlo:dhi]
    model = DataLeakageModel(ref_log, sim.pos, lags=LEAK_LAGS).prepare(Db, flo, fhi)
    S = model.statistics(Db, Yb, flo, fhi, np.ones(fhi - flo))
    model.w = DataLeakageModel.solve(S[0], S[1], 1e-2)
    res = np.stack([Yb[i] - model.predict(Db[i], sim.n_total, flo, fhi) for i in range(min(300, args.b))])
    sim.fit_noise(res)

    # ---- generate N_syn synthetic profiling traces (new random plaintexts) -------------
    print(f"[2/4] Generating {args.nsyn} synthetic profiling traces (new plaintexts)...", flush=True)
    syn_pts = rng.integers(0, 256, (args.nsyn, 16), dtype=np.uint8)
    Xs = emulate_features(pipe, syn_pts, range(args.nsyn))
    glo, ghi = lo + DATASET_OFFSET, hi + DATASET_OFFSET          # SubBytes window in overview coords
    syn = np.empty((args.nsyn, hi - lo), np.float64)
    nrng = np.random.default_rng(2)
    for i in range(args.nsyn):
        d = (Xs[i] - fmean)
        syn[i] = shared[glo:ghi] + model.predict(d, sim.n_total, glo, ghi) + sim.noise(hi - lo, nrng)
    np.savez_compressed(cache_path, syn=syn.astype(np.float32), syn_pts=syn_pts,
                        budget_idx=budget_idx, realfull_idx=realfull_idx)
    return run_attack(args, pts, measured, syn, syn_pts, budget_idx, realfull_idx, attack_idx, lo, hi, t0)


def run_attack(args, pts, measured, syn, syn_pts, budget_idx, realfull_idx, attack_idx, lo, hi, t0):
    syn = syn.astype(np.float64)
    # ---- templates from each profiling source, attack the real held-out set ------------
    print("[3/4] Building templates and attacking real held-out traces...", flush=True)
    real_full = np.asarray(measured[realfull_idx, lo:hi], np.float64)
    real_bud = np.asarray(measured[budget_idx, lo:hi], np.float64)
    Xa_all = np.asarray(measured[attack_idx, lo:hi], np.float64)
    pa = pts[attack_idx]
    hw_full = {b: HW_LUT[SBOX[pts[realfull_idx, b] ^ KEY[b]]] for b in range(16)}
    hw_bud = {b: HW_LUT[SBOX[pts[budget_idx, b] ^ KEY[b]]] for b in range(16)}
    hw_syn = {b: HW_LUT[SBOX[syn_pts[:, b] ^ KEY[b]]] for b in range(16)}

    sources = {"real-full": (real_full, hw_full), "real-budget": (real_bud, hw_bud), "synthetic": (syn, hw_syn)}
    ge = {s: np.zeros(len(N_ATTACK_GRID)) for s in sources}
    solved = {s: [None] * 16 for s in sources}
    for b in range(16):
        peak = MEASURED_SBOX_PEAKS[b]
        for s, (Xp, hwp) in sources.items():
            poi = snr_poi(Xp, hwp[b], peak, lo)                 # window-relative indices
            mu, cinv = templates(Xp[:, poi], hwp[b])
            Xa = Xa_all[:, poi] - Xa_all[:, poi].mean(0)        # centre attack by the target's own mean
            g = guessing_entropy(mu, cinv, Xa, pa[:, b], KEY[b], np.random.default_rng(100 + b))
            ge[s] += np.array(g) / 16
            for j, n in enumerate(N_ATTACK_GRID):
                if g[j] <= 1.5 and solved[s][b] is None:
                    solved[s][b] = n

    # ---- report ------------------------------------------------------------------------
    print("\n" + "=" * 68)
    print(f"Budget B = {args.b} real traces | synthetic N = {args.nsyn} | real-full = {args.realfull}")
    print("=" * 68)
    print(f"{'N_attack':>9}" + "".join(f"{s:>14}" for s in sources))
    for j, n in enumerate(N_ATTACK_GRID):
        print(f"{n:>9}" + "".join(f"{ge[s][j]:>14.2f}" for s in sources))
    def recovered(s):
        return sum(v is not None for v in solved[s])
    def med(s):
        vs = [v for v in solved[s] if v is not None]
        return float(np.median(vs)) if vs else None
    print("\nBytes recovered (GE<=1.5 within grid) / median traces-to-recover:")
    for s in sources:
        print(f"  {s:<12}: {recovered(s):2d}/16   median {med(s)}")
    verdict = ("SUCCESS: synthetic from B traces matches real-full and beats real-budget"
               if recovered("synthetic") >= recovered("real-full") - 1
               and recovered("synthetic") >= recovered("real-budget") else "mixed")
    print(f"\nVerdict: {verdict}")

    out = {"budget": args.b, "n_synthetic": args.nsyn, "n_realfull": args.realfull,
           "attack_grid": N_ATTACK_GRID,
           "mean_guessing_entropy": {s: ge[s].tolist() for s in sources},
           "bytes_recovered": {s: recovered(s) for s in sources},
           "median_traces_to_recover": {s: med(s) for s in sources},
           "per_byte_traces_to_recover": {s: solved[s] for s in sources},
           "verdict": verdict, "seconds": time.time() - t0}
    with open(os.path.join(OUT_DIR, "profiled_attack_v2.json"), "w") as f:
        json.dump(out, f, indent=2)

    plt.figure(figsize=(8, 5))
    styles = {"real-full": ("k", "o", "-"), "real-budget": ("#1f77b4", "s", "--"), "synthetic": ("#d62728", "^", "--")}
    for s in sources:
        c, mk, ls = styles[s]
        lab = {"real-full": f"{args.realfull} real profiling traces",
               "real-budget": f"{args.b} real profiling traces",
               "synthetic": f"Synthetic from {args.b} real traces (ours)"}[s]
        plt.semilogy(N_ATTACK_GRID, ge[s], color=c, marker=mk, ls=ls, label=lab)
    plt.axhline(1, color="gray", lw=0.6)
    plt.xlabel("number of attack traces"); plt.ylabel("guessing entropy (mean rank, 16 bytes)")
    plt.title(f"Profiled attack: synthetic vs real profiling (budget B={args.b})")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "profiled_attack_v2.png"), dpi=110)
    print(f"Saved results/simulator/profiled_attack_v2.json/.png ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
