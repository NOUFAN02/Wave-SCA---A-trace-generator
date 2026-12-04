"""
Experiment: simulator-driven DATA AUGMENTATION for deep-learning side-channel analysis.

Honest question
---------------
An attacker/evaluator is allowed only a SMALL budget of B real traces. Can the waveform
simulator -- calibrated from *only those same B traces* -- generate labelled synthetic
traces that let a neural network recover the key with FEWER real traces than training on the
B real traces alone, and approach the ceiling set by a large real profiling set?

To avoid circularity, EVERYTHING the simulator needs (shared waveform, data-leakage pulses,
coloured noise) is fitted from the B budget traces only. Synthetic traces use fresh random
plaintexts. The attack is always on held-out real traces the simulator never saw.

Model : sklearn MLPClassifier (a multilayer perceptron -- torch/tensorflow are unavailable in
        this environment, so the "deep learning" model is an MLP, which is a standard DL-SCA
        architecture). Target = identity of the first-round S-box output z = Sbox(p_b ^ k_b),
        256 classes, the usual ID leakage model.
Metric: guessing entropy (mean rank of the true key byte) vs number of attack traces.

Two results
-----------
1. Augmentation benefit  (fig_aug_dlsca.png): guessing entropy for
      real-budget (B)  |  synthetic-only (from B)  |  augmented (B real + synthetic)  |  real-full
2. Fidelity -> benefit  (fig_fidelity_benefit.png): degrade the simulator's data-leakage
   amplitude (alpha = 0..1) and measure how attack benefit (guessing entropy / SNR) scales
   with simulator fidelity. Low fidelity  -> synthetic data is useless; high fidelity -> useful.

Phases (cache the expensive emulation):
    python -u scripts/simulator/augmentation_dlsca.py --phase a   # emulate + fit + synthesise (slow)
    python -u scripts/simulator/augmentation_dlsca.py --phase b   # train MLPs + attack + plots (fast)
    python -u scripts/simulator/augmentation_dlsca.py --phase all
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

KEY = np.frombuffer(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"), dtype=np.uint8)
DEVICE_ELF = os.path.join("target_firmware", "build", "tiny_aes_m0_device.elf")
WIN_DATASET = (2000, 6500)          # SubBytes region, dataset coords  -> W = 4500
FIT_WIN = (10150, 24850)            # leakage-fit window, overview coords
LEAK_LAGS = (-90, 130)
OUT_DIR = os.path.join(RESULTS_DIR, "simulator")
CACHE = os.path.join(OUT_DIR, "augmentation_dlsca_cache.npz")

POI_HALF = 250                      # +-250 samples around each byte's S-box peak -> 501 features
BYTES_MAIN = [0, 1, 2, 3]           # bytes averaged for the augmentation-benefit figure
BYTE_FID = 0                        # byte used for the fidelity sweep
GRID = [1, 2, 3, 5, 10, 20, 35, 50, 75, 100, 150, 200]
DRAWS = 40
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]   # data-leakage amplitude for the fidelity sweep


def emulate_features(pipe, pts, idx):
    return np.stack([switching_features(
        pipe.run_trace_simulation(pts[i], max_instructions=0)["execution_log"]) for i in idx])


# ------------------------------------------------------------------ PHASE A: build cache
def build_cache(b, nsyn, attack_pool, realfull):
    t0 = time.time()
    rng = np.random.default_rng(1)
    lo, hi = WIN_DATASET
    W = hi - lo
    glo, ghi = lo + DATASET_OFFSET, hi + DATASET_OFFSET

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

    budget_idx = np.sort(rng.choice(6000, b, replace=False))
    realfull_idx = np.sort(rng.choice(6000, realfull, replace=False))
    attack_idx = np.arange(6000, 6000 + attack_pool)

    # ---- honest calibration: shared waveform from the B budget traces ONLY ----
    print(f"[A1] Calibrating simulator from {b} real traces only ...", flush=True)
    mean_bud = np.asarray(measured[budget_idx], np.float64).mean(0)      # data averages out
    mean_ov = np.zeros(sim.n_total)
    mean_ov[DATASET_OFFSET:DATASET_OFFSET + T] = mean_bud[:sim.n_total - DATASET_OFFSET]
    sim.fit_shared(mean_ov, FIT_WIN)
    shared = sim.shared()

    # ---- data-leakage pulses from the same B traces ----
    print(f"[A2] Emulating {b} budget plaintexts + fitting leakage model ...", flush=True)
    Xb = emulate_features(pipe, pts, budget_idx)
    fmean = Xb.mean(0)
    Db = (Xb - fmean).astype(np.float64)
    Yb = np.asarray(measured[budget_idx, dlo:dhi], np.float64) - mean_bud[dlo:dhi]
    model = DataLeakageModel(ref_log, sim.pos, lags=LEAK_LAGS).prepare(Db, flo, fhi)
    S = model.statistics(Db, Yb, flo, fhi, np.ones(fhi - flo))
    model.w = DataLeakageModel.solve(S[0], S[1], 1e-2)
    res = np.stack([Yb[i] - model.predict(Db[i], sim.n_total, flo, fhi)
                    for i in range(min(300, b))])
    sim.fit_noise(res)

    # ---- synthesise N traces, keep leakage and noise components SEPARATE ----
    print(f"[A3] Emulating {nsyn} synthetic plaintexts + synthesising components ...", flush=True)
    syn_pts = rng.integers(0, 256, (nsyn, 16), dtype=np.uint8)
    Xs = emulate_features(pipe, syn_pts, range(nsyn))
    shared_win = shared[glo:ghi].astype(np.float32)
    leak = np.empty((nsyn, W), np.float32)
    noise_base = np.empty((nsyn, W), np.float32)
    nrng = np.random.default_rng(2)
    for i in range(nsyn):
        leak[i] = model.predict((Xs[i] - fmean), sim.n_total, glo, ghi)
        noise_base[i] = sim.noise(W, nrng)
        if (i + 1) % 500 == 0:
            print(f"      {i + 1}/{nsyn}", flush=True)

    np.savez_compressed(CACHE, shared_win=shared_win, leak=leak, noise_base=noise_base,
                        syn_pts=syn_pts, budget_idx=budget_idx, realfull_idx=realfull_idx,
                        attack_idx=attack_idx, win=np.array(WIN_DATASET),
                        meta=np.array([b, nsyn, attack_pool, realfull]))
    print(f"[A] cache saved -> {CACHE}  ({time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------ MLP + attack helpers
def poi_slice(b, lo):
    c = MEASURED_SBOX_PEAKS[b] - lo
    return slice(max(0, c - POI_HALF), c + POI_HALF + 1)


def train_mlp(Xtr, ytr, seed):
    from sklearn.neural_network import MLPClassifier
    mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-9
    clf = MLPClassifier(hidden_layer_sizes=(256, 128), activation="relu", alpha=1e-3,
                        batch_size=128, learning_rate_init=1e-3, max_iter=80,
                        early_stopping=False, random_state=seed)
    clf.fit((Xtr - mu) / sd, ytr)
    return clf, mu, sd


def proba_full(clf, Xa):
    """predict_proba mapped onto all 256 classes (classes the model never saw -> 0)."""
    p = clf.predict_proba(Xa)
    full = np.zeros((Xa.shape[0], 256), np.float64)
    full[:, clf.classes_] = p
    return full


def ge_curve(proba, pa_b, true_k, rng):
    logp = np.log(proba + 1e-12)
    guesses = np.arange(256, dtype=np.uint8)
    sb = SBOX[(pa_b[:, None] ^ guesses[None, :])]          # (Na,256) class per key guess
    ll = np.take_along_axis(logp, sb, axis=1)              # (Na,256) log-likelihood
    Na = proba.shape[0]
    out = []
    for n in GRID:
        if n > Na:
            out.append(out[-1] if out else 128.0); continue
        ranks = np.empty(DRAWS)
        for d in range(DRAWS):
            sel = rng.choice(Na, n, replace=False)
            score = ll[sel].sum(0)
            ranks[d] = np.where(np.argsort(-score) == true_k)[0][0] + 1
        out.append(float(ranks.mean()))
    return out


def snr_db(X, hw):
    classes = np.unique(hw)
    means = np.stack([X[hw == k].mean(0) for k in classes])
    within = np.mean([X[hw == k].var(0) for k in classes], axis=0)
    snr = means.var(0) / (within + 1e-12)
    return 10 * np.log10(snr.max() + 1e-12)


# ------------------------------------------------------------------ PHASE B: train + attack
def run_attack():
    t0 = time.time()
    c = np.load(CACHE)
    shared_win, leak, noise_base = c["shared_win"], c["leak"], c["noise_base"]
    syn_pts, budget_idx, realfull_idx, attack_idx = (c["syn_pts"], c["budget_idx"],
                                                     c["realfull_idx"], c["attack_idx"])
    lo, hi = map(int, c["win"]); b = int(c["meta"][0]); nsyn = leak.shape[0]

    with open(PLAINTEXTS_PATH) as f:
        pts = np.array([list(bytes.fromhex(l.strip())) for l in f if l.strip()], dtype=np.uint8)
    measured = np.load(TRACES_PATH, mmap_mode="r")

    real_bud = np.asarray(measured[budget_idx, lo:hi], np.float64)
    real_full = np.asarray(measured[realfull_idx, lo:hi], np.float64)
    attack = np.asarray(measured[attack_idx, lo:hi], np.float64)
    pa = pts[attack_idx]
    syn_full = (shared_win[None, :] + leak + noise_base).astype(np.float64)   # alpha=1, full fidelity

    # ---------- 1. augmentation-benefit figure (avg over BYTES_MAIN) ----------
    print("[B1] Augmentation benefit: training MLPs (real-budget / synthetic / augmented / real-full)",
          flush=True)
    sources = ["real-budget", "synthetic", "augmented", "real-full"]
    ge = {s: np.zeros(len(GRID)) for s in sources}
    for bi in BYTES_MAIN:
        sl = poi_slice(bi, lo)
        Xa = attack[:, sl]; tk = int(KEY[bi])
        # per-DOMAIN standardisation: normalise the (unlabelled) attack traces by their OWN
        # mean/std, not the training set's. This closes the synthetic->real domain gap, since
        # synthetic and real traces have slightly different variance profiles.
        amu, asd = Xa.mean(0), Xa.std(0) + 1e-9
        yb = SBOX[pts[budget_idx, bi] ^ KEY[bi]]
        yf = SBOX[pts[realfull_idx, bi] ^ KEY[bi]]
        ys = SBOX[syn_pts[:, bi] ^ KEY[bi]]
        train = {
            "real-budget": (real_bud[:, sl], yb),
            "synthetic":   (syn_full[:, sl], ys),
            "augmented":   (np.vstack([real_bud[:, sl], syn_full[:, sl]]), np.concatenate([yb, ys])),
            "real-full":   (real_full[:, sl], yf),
        }
        for s in sources:
            Xtr, ytr = train[s]
            clf, mu, sd = train_mlp(Xtr, ytr, seed=10 + bi)
            proba = proba_full(clf, (Xa - amu) / asd)
            g = ge_curve(proba, pa[:, bi], tk, np.random.default_rng(100 + bi))
            ge[s] += np.array(g) / len(BYTES_MAIN)
            print(f"    byte {bi:2d} {s:<12} GE@{GRID[-1]}={g[-1]:.1f}", flush=True)

    # ---------- 2. fidelity -> benefit (byte BYTE_FID, synthetic-only) ----------
    print("[B2] Fidelity sweep: degrade leakage amplitude alpha and re-attack", flush=True)
    sl = poi_slice(BYTE_FID, lo)
    Xa = attack[:, sl]; tk = int(KEY[BYTE_FID])
    amu, asd = Xa.mean(0), Xa.std(0) + 1e-9            # per-domain standardisation (see B1)
    ys = SBOX[syn_pts[:, BYTE_FID] ^ KEY[BYTE_FID]]
    hw_a = HW_LUT[SBOX[pa[:, BYTE_FID] ^ KEY[BYTE_FID]]]
    fid = {"alpha": [], "snr_db": [], "ge_final": [], "ge_curve": []}
    for a in ALPHAS:
        Xsyn = (shared_win[None, :] + a * leak + noise_base)[:, sl].astype(np.float64)
        clf, mu, sd = train_mlp(Xsyn, ys, seed=7)
        proba = proba_full(clf, (Xa - amu) / asd)
        g = ge_curve(proba, pa[:, BYTE_FID], tk, np.random.default_rng(55))
        s = snr_db(Xsyn, HW_LUT[ys])
        fid["alpha"].append(a); fid["snr_db"].append(float(s))
        fid["ge_final"].append(g[-1]); fid["ge_curve"].append(g)
        print(f"    alpha={a:.2f}  synthetic SNR={s:6.1f} dB  GE@{GRID[-1]}={g[-1]:.1f}", flush=True)
    real_snr = snr_db(attack, hw_a)

    # ---------- report ----------
    def t2r(curve):
        for n, v in zip(GRID, curve):
            if v <= 1.5:
                return n
        return None
    summary = {
        "budget_B": b, "n_synthetic": nsyn, "bytes_main": BYTES_MAIN, "grid": GRID,
        "guessing_entropy": {s: ge[s].tolist() for s in sources},
        "traces_to_recover": {s: t2r(ge[s]) for s in sources},
        "fidelity_sweep": {"byte": BYTE_FID, "real_snr_db": float(real_snr),
                           "alpha": fid["alpha"], "snr_db": fid["snr_db"],
                           "ge_final": fid["ge_final"]},
        "seconds": time.time() - t0,
    }
    with open(os.path.join(OUT_DIR, "augmentation_dlsca.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print(f"DATA-AUGMENTATION DL-SCA  (budget B={b} real, N_syn={nsyn}, MLP, ID model)")
    print("=" * 70)
    print(f"{'N_attack':>9}" + "".join(f"{s:>13}" for s in sources))
    for j, n in enumerate(GRID):
        print(f"{n:>9}" + "".join(f"{ge[s][j]:>13.2f}" for s in sources))
    print("\nTraces to reach GE<=1.5 (full byte recovery):")
    for s in sources:
        print(f"  {s:<12}: {summary['traces_to_recover'][s]}")
    print("\nFidelity -> benefit (byte %d, synthetic-only):" % BYTE_FID)
    print(f"  real traces SNR = {real_snr:.1f} dB")
    for a, s, gf in zip(fid["alpha"], fid["snr_db"], fid["ge_final"]):
        print(f"  alpha={a:.2f}  SNR={s:6.1f} dB  GE@{GRID[-1]}={gf:.1f}")

    # ---------- figures ----------
    plt.figure(figsize=(8, 5))
    st = {"real-budget": ("#1f77b4", "s", "--"), "synthetic": ("#d62728", "^", "--"),
          "augmented": ("#2ca02c", "o", "-"), "real-full": ("k", "D", "-")}
    lab = {"real-budget": f"{b} real only", "synthetic": f"synthetic only (from {b} real)",
           "augmented": f"{b} real + synthetic (augmented)", "real-full": "4000 real (ceiling)"}
    for s in sources:
        col, mk, ls = st[s]
        plt.semilogy(GRID, ge[s], color=col, marker=mk, ls=ls, label=lab[s])
    plt.axhline(1, color="gray", lw=0.6)
    plt.xlabel("number of attack traces"); plt.ylabel("guessing entropy (mean rank, bytes 0-3)")
    plt.title(f"DL-SCA data augmentation (MLP, ID model, budget B={b})")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "augmentation_dlsca.png"), dpi=120)

    fig, ax1 = plt.subplots(figsize=(7.5, 5))
    ax1.plot(fid["snr_db"], fid["ge_final"], "o-", color="#6a3d9a", lw=2, ms=7)
    for a, s, gf in zip(fid["alpha"], fid["snr_db"], fid["ge_final"]):
        ax1.annotate(f"a={a:g}", (s, gf), textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax1.axhline(1, color="gray", lw=0.6)
    ax1.set_xlabel("synthetic-trace fidelity  =  leakage SNR (dB)")
    ax1.set_ylabel(f"guessing entropy at {GRID[-1]} attack traces (byte {BYTE_FID})")
    ax1.set_title("Attack benefit scales with simulator fidelity")
    ax1.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fidelity_benefit.png"), dpi=120)
    print(f"\nSaved augmentation_dlsca.json/.png + fidelity_benefit.png  ({time.time() - t0:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["a", "b", "all"], default="all")
    ap.add_argument("--b", type=int, default=500)
    ap.add_argument("--nsyn", type=int, default=2500)
    ap.add_argument("--attack-pool", type=int, default=1000)
    ap.add_argument("--realfull", type=int, default=4000)
    args = ap.parse_args()
    if args.phase in ("a", "all"):
        if os.path.exists(CACHE) and args.phase == "all":
            print(f"[A] cache exists ({CACHE}); skipping generation.")
        else:
            build_cache(args.b, args.nsyn, args.attack_pool, args.realfull)
    if args.phase in ("b", "all"):
        run_attack()


if __name__ == "__main__":
    main()
