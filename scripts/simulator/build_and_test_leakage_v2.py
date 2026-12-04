"""
Leakage model v2 (per-mnemonic pulse shapes + HW of written register value) and the same
round-1 per-operation test as round1_leakage_test.py, so the two are directly comparable.

  training traces : the same 1500 traces from 0-5999 as v1
  alpha selection : 1200 / 300 split of the training traces (validation = trace-to-trace
                    variance explained); then refit on all 1500
  test            : traces 6000-6999 (never used), real vs synthetic of the same plaintexts,
                    CPA with HW of ARK0 / SB / MC / ARK1 for all 16 bytes
  leave-MC-out    : kernels refitted with the round-1 MixColumns code excluded

Outputs: profiles/data_leakage_v2.npz, results/simulator/leakage_v2.json/.png,
         results/simulator/example_full_traces_v2.npy

Run from the project root:  python -u scripts/simulator/build_and_test_leakage_v2.py
"""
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
from framework.firmware.firmware_image import load_firmware
from framework.models.aes import SBOX, HW_LUT
from framework.paths import TRACES_PATH, PLAINTEXTS_PATH, RESULTS_DIR
from framework.waveform.full_trace_simulator import FullTraceSimulator, DATASET_OFFSET
from framework.waveform.data_leakage_model import DataLeakageModel, switching_features, FEATURES
from scripts.match_firmware_build import intermediates
from scripts.simulator.round1_leakage_test import round_key1, compare, summarize

KEY = np.frombuffer(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"), dtype=np.uint8)
DEVICE_ELF = os.path.join("target_firmware", "build", "tiny_aes_m0_device.elf")
OUT_DIR = os.path.join(RESULTS_DIR, "simulator")
CACHE = os.path.join(OUT_DIR, "emulated_features_v2.npz")
FIT_WIN = (10150, 24850)
TRAIN_POOL = 6000
ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1)
LEAK_LAGS = (-90, 130)     # loads/stores can leak up to ~4 cycles before the emulated start (see docs)


def emulate(pipe, P, idx):
    out, ref = [], None
    for k, i in enumerate(idx):
        log = pipe.run_trace_simulation(P[i], max_instructions=0)["execution_log"]
        sig = [e["address"] for e in log]
        if ref is None:
            ref = sig
        elif sig != ref:
            raise RuntimeError(f"instruction sequence differs for plaintext {i}")
        out.append(switching_features(log))
        if (k + 1) % 250 == 0:
            print(f"    {k + 1}/{len(idx)}", flush=True)
    return np.stack(out)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--lag-lo", type=int, default=LEAK_LAGS[0], help="earliest kernel lag (default -90)")
    ap.add_argument("--tag", default="", help="suffix for result files; with a tag the model/example files are not overwritten")
    args = ap.parse_args()
    lags = (args.lag_lo, LEAK_LAGS[1])
    tag = args.tag
    t0 = time.time()
    with open(PLAINTEXTS_PATH) as f:
        P = np.array([list(bytes.fromhex(l.strip())) for l in f if l.strip()], dtype=np.uint8)
    traces = np.load(TRACES_PATH, mmap_mode="r")
    c1 = np.load(os.path.join(OUT_DIR, "emulated_features.npz"))
    train_idx, test_idx = c1["train_idx"], c1["test_idx"]

    pipe = FirmwareAESPipeline(KEY, elf_path=DEVICE_ELF, samples_per_cycle=15.6)
    ref_log = pipe.run_trace_simulation(P[0], max_instructions=0)["execution_log"]
    if os.path.exists(CACHE):
        c = np.load(CACHE); X_tr, X_te = c["train"], c["test"]
        print("Loaded cached v2 features.")
    else:
        print("Emulating training and held-out encryptions (v2 features)...")
        X_tr = emulate(pipe, P, train_idx); X_te = emulate(pipe, P, test_idx)
        np.savez(CACHE, train=X_tr, test=X_te, train_idx=train_idx, test_idx=test_idx)
    sbox = pipe.sbox_addr
    first_sb = next(e["start_cycle"] for e in ref_log for m in e["mem_events"]
                    if m["access"] == "READ" and sbox <= m["address"] < sbox + 256)

    lo, hi = FIT_WIN
    dlo, dhi = lo - DATASET_OFFSET, hi - DATASET_OFFSET
    mean = np.zeros(traces.shape[1])
    for s in range(0, TRAIN_POOL, 1000):
        mean += np.asarray(traces[s:s + 1000], np.float64).sum(0)
    mean /= TRAIN_POOL

    sim = FullTraceSimulator(ref_log, first_sb)
    mean_ov = np.zeros(sim.n_total); mean_ov[DATASET_OFFSET:DATASET_OFFSET + len(mean)] = mean
    sim.fit_shared(mean_ov, FIT_WIN)
    shared = sim.shared()

    fmean = X_tr.mean(0)
    D_tr = (X_tr - fmean).astype(np.float32); D_te = (X_te - fmean).astype(np.float32)
    Y_tr = np.asarray(traces[train_idx, dlo:dhi], np.float64) - mean[dlo:dhi]
    Y_te = np.asarray(traces[test_idx, dlo:dhi], np.float64) - mean[dlo:dhi]
    full_mask = np.ones(hi - lo)

    model = DataLeakageModel(ref_log, sim.pos, lags=lags).prepare(D_tr, lo, hi)
    print(f"{len(model.blocks)} (group, feature) kernels x {model.nb} basis = "
          f"{len(model.blocks) * model.nb} parameters; groups: "
          f"{sorted({g for g, _ in model.blocks})}")

    # ---- alpha selection on a 1200/300 split of the training traces
    n_fit = 1200
    print("Sufficient statistics (fit part)...", flush=True)
    S_fit = model.statistics(D_tr[:n_fit], Y_tr[:n_fit], lo, hi, full_mask)
    best = None
    for a in ALPHAS:
        model.w = DataLeakageModel.solve(S_fit[0], S_fit[1], a)
        pv = np.stack([model.predict(D_tr[i], sim.n_total, lo, hi) for i in range(n_fit, len(D_tr))])
        ve = float(1 - np.sum((Y_tr[n_fit:] - pv) ** 2) / np.sum(Y_tr[n_fit:] ** 2))
        print(f"  alpha {a:g}: validation variance explained {ve * 100:.2f}%")
        if best is None or ve > best[1]:
            best = (a, ve)
    alpha = best[0]
    print("Sufficient statistics (validation part) and refit on all training traces...", flush=True)
    S_val = model.statistics(D_tr[n_fit:], Y_tr[n_fit:], lo, hi, full_mask)
    XtX, Xty = S_fit[0] + S_val[0], S_fit[1] + S_val[1]
    model.w = DataLeakageModel.solve(XtX, Xty, alpha)

    # ---- noise from training residuals after the data model
    res = np.stack([Y_tr[i] - model.predict(D_tr[i], sim.n_total, lo, hi) for i in range(300)])
    sim.fit_noise(res)

    def synth(m, seed):
        rng = np.random.default_rng(seed)
        return np.stack([shared[lo:hi] + m.predict(D_te[i], sim.n_total, lo, hi) + sim.noise(hi - lo, rng)
                         for i in range(len(D_te))])

    Pt = P[test_idx]
    ark0, sb, mc = intermediates(Pt)
    ops = {"ARK0": ark0, "SB": sb, "MC": mc, "ARK1": mc ^ round_key1(KEY)[None, :]}
    real = np.asarray(traces[test_idx, dlo:dhi], np.float64)
    pred_te = np.stack([model.predict(D_te[i], sim.n_total, lo, hi) for i in range(len(D_te))])
    ve_test = float(1 - np.sum((Y_te - pred_te) ** 2) / np.sum(Y_te ** 2))
    per_sample = 1 - np.sum((Y_te - pred_te) ** 2, 0) / np.sum(Y_te ** 2, 0)
    print(f"Held-out: data model explains {ve_test * 100:.2f}% of trace-to-trace variance "
          f"(best sample {per_sample.max() * 100:.1f}%; v1: 1.0% / 17.9%)")

    syn = synth(model, 7)
    print("Round-1 per-operation leakage, 1000 held-out traces (real) vs same plaintexts (synthetic):")
    results, curves = {}, {}
    for name, v in ops.items():
        rows, Cr, Cs = compare(name, v, real, syn, lo)
        results[name] = {"summary": summarize(name, rows), "bytes": rows}
        curves[name] = (Cr, Cs)

    # ---- leave-MixColumns-out
    img = load_firmware(DEVICE_ELF)
    xt = img.symbols["xtime"]
    in_r1 = (sim.pos >= lo) & (sim.pos < hi)
    is_xt = np.array([xt.address <= (e["address"] & ~1) < xt.address + xt.size for e in ref_log])
    mc_pos = sim.pos[in_r1 & is_xt]
    mc_lo, mc_hi = int(mc_pos.min()) - 150, int(mc_pos.max()) + 150
    mask = np.ones(hi - lo); mask[mc_lo - lo:mc_hi - lo] = 0
    print(f"\nLeave-MixColumns-out (excluding dataset samples {mc_lo - DATASET_OFFSET}-{mc_hi - DATASET_OFFSET})...",
          flush=True)
    m_lo = DataLeakageModel(ref_log, sim.pos, lags=lags).prepare(D_tr, lo, hi)
    S = m_lo.statistics(D_tr, Y_tr, lo, hi, mask)
    m_lo.w = DataLeakageModel.solve(S[0], S[1], alpha)
    syn_lo = synth(m_lo, 7)
    results_lo = {}
    for name in ("MC", "SB"):
        rows, _, _ = compare(name, ops[name], real, syn_lo, lo)
        results_lo[name] = {"summary": summarize(name, rows), "bytes": rows}

    # ---- key recovery on synthetic traces (SB)
    Xc = (syn - syn.mean(0)) / (syn.std(0) + 1e-12)
    rec = []
    for b in range(16):
        H = HW_LUT[SBOX[Pt[:, b][:, None] ^ np.arange(256)[None, :]]].astype(np.float64)
        H = (H - H.mean(0)) / H.std(0)
        rec.append(int(np.argmax(np.max(np.abs(H.T @ Xc), axis=1))))
    rec = bytes(rec).hex().upper()
    print(f"\nCPA key recovery on 1000 synthetic traces: {rec} "
          f"({'correct' if rec == KEY.tobytes().hex().upper() else 'WRONG'})")

    # ---- example complete 10-round traces
    rng = np.random.default_rng(3)
    ex = np.stack([shared + model.predict(D_te[i], sim.n_total) + sim.noise(sim.n_total, rng) for i in range(3)])
    if not tag:
      np.save(os.path.join(OUT_DIR, "example_full_traces_v2.npy"), ex.astype(np.float32))
      np.savez(os.path.join("profiles", "data_leakage_v2.npz"), w=model.w, feat_mean=fmean,
             blocks=json.dumps({f"{g}|{f}": c for (g, f), c in model.blocks.items()}),
             groups=model.groups, alpha=alpha, noise_kernel=sim.noise_kernel, noise_std=sim.noise_std,
             shared_w=sim.shared_w)

    out = {"lags": list(lags), "alpha": alpha, "validation_variance_explained": best[1], "heldout_variance_explained": ve_test,
           "heldout_best_sample": float(per_sample.max()), "n_kernels": len(model.blocks),
           "full_model": results, "leave_mixcolumns_out": {"excluded_dataset_samples":
                                                            [mc_lo - DATASET_OFFSET, mc_hi - DATASET_OFFSET], **results_lo},
           "synthetic_key_recovery": rec, "seconds": time.time() - t0}
    with open(os.path.join(OUT_DIR, f"leakage_v2{tag}.json"), "w") as f:
        json.dump(out, f, indent=2)

    fig, ax = plt.subplots(4, 1, figsize=(16, 12), sharex=True)
    xs = np.arange(lo, hi) - DATASET_OFFSET
    for a, (name, (Cr, Cs)) in zip(ax, curves.items()):
        a.plot(xs, Cr[0], lw=0.6, color="k", label="real"); a.plot(xs, Cs[0], lw=0.6, label="synthetic v2")
        a.set_title(f"{name}, byte 0: CPA curve (HW), 1000 held-out plaintexts"); a.legend(loc="upper right", fontsize=8)
    ax[-1].set_xlabel("dataset sample")
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, f"leakage_v2{tag}.png"), dpi=90)
    print(f"Saved results/simulator/leakage_v2{tag}.* ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
