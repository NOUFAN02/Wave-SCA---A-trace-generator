"""
Step 2: per-operation key-leakage test in round 1 (real vs synthetic), all 16 bytes.

Intermediates (known P and K):
    ARK0 = P ^ K                 (round-0 AddRoundKey output)
    SB   = SBox(P ^ K)           (round-1 SubBytes output)
    MC   = MixColumns(ShiftRows(SB))
    ARK1 = MC ^ K1               (round-1 AddRoundKey output = input of round 2)

For each intermediate and byte: CPA with HW(value) on 1000 held-out REAL traces (6000-6999)
and on 1000 SYNTHETIC traces of the same plaintexts (simulator incl. noise). Reported per
byte: peak |r| and its sample for both, and the correlation between the two CPA curves.

Leave-MixColumns-out: the data-leakage kernels are refitted with all samples of the round-1
MixColumns code excluded; MC (and ARK1) leakage is then predicted from kernels learned only
on other code.

Run after build_full_simulator.py:  python scripts/simulator/round1_leakage_test.py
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
from scripts.match_firmware_build import intermediates

KEY = np.frombuffer(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"), dtype=np.uint8)
DEVICE_ELF = os.path.join("target_firmware", "build", "tiny_aes_m0_device.elf")
OUT_DIR = os.path.join(RESULTS_DIR, "simulator")
FIT_WIN = (10150, 24850)
TRAIN_POOL = 6000
RCON = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36]


def round_key1(k):
    w = [list(k[4 * i:4 * i + 4]) for i in range(4)]
    t = w[3][1:] + w[3][:1]
    t = [int(SBOX[b]) for b in t]
    t[0] ^= RCON[0]
    out = []
    prev = [a ^ b for a, b in zip(w[0], t)]
    out += prev
    for i in range(1, 4):
        prev = [a ^ b for a, b in zip(w[i], prev)]
        out += prev
    return np.array(out, np.uint8)


def cpa_curves(values, X):
    """values (N,16) uint8, X (N,S) traces -> (16,S) Pearson r of HW(value byte) with each sample."""
    Xc = (X - X.mean(0)) / (X.std(0) + 1e-12)
    H = HW_LUT[values].astype(np.float64)
    Hc = (H - H.mean(0)) / (H.std(0) + 1e-12)
    return Hc.T @ Xc / len(X)


def build(sim_kwargs, base_tr, traces, train_idx, mean, ref_log, first_sb, fit_mask):
    sim = FullTraceSimulator(ref_log, first_sb, **sim_kwargs)
    lo, hi = FIT_WIN
    dlo, dhi = lo - DATASET_OFFSET, hi - DATASET_OFFSET
    mean_ov = np.zeros(sim.n_total); mean_ov[DATASET_OFFSET:DATASET_OFFSET + len(mean)] = mean
    sim.fit_shared(mean_ov, FIT_WIN)
    R_tr = np.asarray(traces[train_idx, dlo:dhi], np.float64) - mean[dlo:dhi]
    sim.fit_data(base_tr.astype(np.float64), R_tr, fit_mask, lo, hi)
    res = np.stack([R_tr[i] - sim.data(base_tr[i].astype(np.float64), lo, hi) for i in range(300)])
    sim.fit_noise(res)
    return sim


def synth_set(sim, base_te, lo, hi, seed):
    rng = np.random.default_rng(seed)
    shared = sim.shared()
    return np.stack([sim.synthesize(b.astype(np.float64), lo, hi, rng=rng, shared=shared) for b in base_te])


def compare(name, vals, real, syn, lo):
    Cr, Cs = cpa_curves(vals, real), cpa_curves(vals, syn)
    rows = []
    for b in range(16):
        ir, is_ = int(np.argmax(np.abs(Cr[b]))), int(np.argmax(np.abs(Cs[b])))
        rows.append({"byte": b, "real_peak": float(abs(Cr[b, ir])), "syn_peak": float(abs(Cs[b, is_])),
                     "real_sample": ir + lo - DATASET_OFFSET, "syn_sample": is_ + lo - DATASET_OFFSET,
                     "curve_r": float(np.corrcoef(Cr[b], Cs[b])[0, 1])})
    return rows, Cr, Cs


def summarize(name, rows):
    rp = np.mean([r["real_peak"] for r in rows]); sp = np.mean([r["syn_peak"] for r in rows])
    cr = np.mean([r["curve_r"] for r in rows])
    dpos = np.median([abs(r["real_sample"] - r["syn_sample"]) for r in rows])
    print(f"  {name:5s} mean peak |r|: real {rp:.3f} synthetic {sp:.3f} | CPA-curve similarity r = {cr:.3f} "
          f"| median peak offset {dpos:.0f} samples")
    return {"real_mean_peak": rp, "syn_mean_peak": sp, "curve_similarity": cr, "median_peak_offset": float(dpos)}


def main():
    t0 = time.time()
    c = np.load(os.path.join(OUT_DIR, "emulated_features.npz"))
    base_tr, base_te, train_idx, test_idx = c["train"], c["test"], c["train_idx"], c["test_idx"]
    with open(PLAINTEXTS_PATH) as f:
        P = np.array([list(bytes.fromhex(l.strip())) for l in f if l.strip()], dtype=np.uint8)
    traces = np.load(TRACES_PATH, mmap_mode="r")
    mean = np.zeros(traces.shape[1])
    for s in range(0, TRAIN_POOL, 1000):
        mean += np.asarray(traces[s:s + 1000], np.float64).sum(0)
    mean /= TRAIN_POOL

    pipe = FirmwareAESPipeline(KEY, elf_path=DEVICE_ELF, samples_per_cycle=15.6)
    ref_log = pipe.run_trace_simulation(P[0], max_instructions=0)["execution_log"]
    sbox = pipe.sbox_addr
    first_sb = next(e["start_cycle"] for e in ref_log for m in e["mem_events"]
                    if m["access"] == "READ" and sbox <= m["address"] < sbox + 256)

    lo, hi = FIT_WIN
    dlo, dhi = lo - DATASET_OFFSET, hi - DATASET_OFFSET
    real = np.asarray(traces[test_idx, dlo:dhi], np.float64)
    Pt = P[test_idx]
    ark0, sb, mc = intermediates(Pt)
    ark1 = mc ^ round_key1(KEY)[None, :]
    ops = {"ARK0": ark0, "SB": sb, "MC": mc, "ARK1": ark1}

    # ---- full model
    print("Building simulator (all round-1 code)...")
    sim = build({}, base_tr, traces, train_idx, mean, ref_log, first_sb, np.ones(hi - lo, bool))
    syn = synth_set(sim, base_te, lo, hi, seed=7)
    print("Round-1 per-operation leakage, 1000 held-out traces (real) vs same plaintexts (synthetic):")
    results, curves = {}, {}
    for name, v in ops.items():
        rows, Cr, Cs = compare(name, v, real, syn, lo)
        results[name] = {"summary": summarize(name, rows), "bytes": rows}
        curves[name] = (Cr, Cs)

    # ---- leave-MixColumns-out
    img = load_firmware(DEVICE_ELF)
    xt = img.symbols["xtime"]
    pos = sim.pos
    in_r1 = (pos >= lo) & (pos < hi)
    is_xt = np.array([xt.address <= (e["address"] & ~1) < xt.address + xt.size for e in ref_log])
    mc_pos = pos[in_r1 & is_xt]
    # MixColumns body = from first to last xtime call of round 1, plus the column stores around them
    mc_lo, mc_hi = int(mc_pos.min()) - 150, int(mc_pos.max()) + 150
    mask = np.ones(hi - lo, bool); mask[mc_lo - lo: mc_hi - lo] = False
    print(f"\nLeave-MixColumns-out: excluding overview samples {mc_lo}-{mc_hi} "
          f"(dataset {mc_lo - DATASET_OFFSET}-{mc_hi - DATASET_OFFSET}) from the data-kernel fit")
    sim_lo = build({}, base_tr, traces, train_idx, mean, ref_log, first_sb, mask)
    syn_lo = synth_set(sim_lo, base_te, lo, hi, seed=7)
    results_lo = {}
    for name in ("MC", "ARK1", "SB"):
        rows, _, _ = compare(name, ops[name], real, syn_lo, lo)
        results_lo[name] = {"summary": summarize(name, rows), "bytes": rows}

    # ---- key recovery on synthetic traces from SB (sanity)
    Cs_sb = curves["SB"][1]
    Hk = np.zeros((16, 256))
    Xc = (syn - syn.mean(0)) / (syn.std(0) + 1e-12)
    for b in range(16):
        for k in range(256):
            h = HW_LUT[SBOX[Pt[:, b] ^ k]].astype(np.float64)
            h = (h - h.mean()) / h.std()
            Hk[b, k] = np.max(np.abs(h @ Xc)) / len(h)
    rec = bytes(int(np.argmax(Hk[b])) for b in range(16)).hex().upper()
    print(f"\nCPA key recovery on 1000 synthetic traces: {rec} ({'correct' if rec == KEY.tobytes().hex().upper() else 'WRONG'})")

    with open(os.path.join(OUT_DIR, "round1_leakage_test.json"), "w") as f:
        json.dump({"heldout_traces": [int(test_idx[0]), int(test_idx[-1])], "full_model": results,
                   "leave_mixcolumns_out": {"excluded_overview_samples": [mc_lo, mc_hi], **results_lo},
                   "synthetic_key_recovery": rec}, f, indent=2)

    fig, ax = plt.subplots(4, 1, figsize=(16, 12), sharex=True)
    xs = np.arange(lo, hi) - DATASET_OFFSET
    for a, (name, (Cr, Cs)) in zip(ax, curves.items()):
        b = 0
        a.plot(xs, Cr[b], lw=0.6, color="k", label="real")
        a.plot(xs, Cs[b], lw=0.6, label="synthetic")
        a.set_title(f"{name}, byte 0: CPA curve (HW), 1000 held-out plaintexts"); a.legend(loc="upper right", fontsize=8)
    ax[-1].set_xlabel("dataset sample")
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "round1_leakage_test.png"), dpi=90)
    print(f"Saved results/simulator/round1_leakage_test.* ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
