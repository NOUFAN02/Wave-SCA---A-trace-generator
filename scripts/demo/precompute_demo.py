"""
Precompute everything the live demo needs, so the Streamlit viewer only loads and plots.

For 50 test plaintexts (held-out, 6000-6999) it caches:
  * round-1 predicted traces (shared + key leakage, noise-free) for ELMO / ABBY-style / ours
  * the measured round-1 trace of the same plaintext
  * per-trace correlation (synthetic vs real) for each model
  * ONE full 10-round shared waveform per model (the shape model is plaintext-independent) and
    the measured overview trace
  * the standing comparison and leakage tables (from results/)

Models are rebuilt from cached emulator features (no re-emulation): ours is reconstructed from
profiles/data_leakage_v2.npz; the ABBY-style baseline and ELMO are refitted from cached features
(fast). Output: results/demo/demo_cache.npz (+ demo_meta.json).

Run from the project root:  python -u scripts/demo/precompute_demo.py [--n 50]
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

from framework.firmware.firmware_aes_pipeline import FirmwareAESPipeline
from framework.paths import TRACES_PATH, PLAINTEXTS_PATH, RESULTS_DIR
from framework.waveform.full_trace_simulator import FullTraceSimulator, DATASET_OFFSET, stamp
from framework.waveform.data_leakage_model import DataLeakageModel
from scripts.baseline.cycle_level_baseline import (SharedBaseline, LeakBaseline, conv_lag, ridge,
                                                   BASIS, LAGS, noise_from)
from scripts.baseline.elmo_published import fit_pulse

KEY = np.frombuffer(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"), dtype=np.uint8)
DEVICE_ELF = os.path.join("target_firmware", "build", "tiny_aes_m0_device.elf")
OUT_DIR = os.path.join(RESULTS_DIR, "demo")
FIT_WIN = (10150, 24850)
TRAIN_POOL = 6000
LEAK_LAGS = (-90, 130)


def r2(p, y):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def per_trace_r(pred, real):
    a = pred - pred.mean(1, keepdims=True); b = real - real.mean(1, keepdims=True)
    return (np.sum(a * b, 1) / (np.sqrt(np.sum(a ** 2, 1) * np.sum(b ** 2, 1)) + 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    with open(PLAINTEXTS_PATH) as f:
        P = np.array([list(bytes.fromhex(l.strip())) for l in f if l.strip()], dtype=np.uint8)
    traces = np.load(TRACES_PATH, mmap_mode="r")
    overview = np.load(os.path.join("data", "overview_trace.npy")).astype(np.float32)
    cv = np.load(os.path.join(RESULTS_DIR, "simulator", "emulated_features_v2.npz"))
    X_tr, X_te, train_idx, test_idx = cv["train"], cv["test"], cv["train_idx"], cv["test_idx"]
    Vel = np.load(os.path.join(RESULTS_DIR, "baseline", "elmo_values.npz"))
    V_tr, V_te = Vel["train"], Vel["test"]

    lo, hi = FIT_WIN
    dlo, dhi = lo - DATASET_OFFSET, hi - DATASET_OFFSET
    mean = np.zeros(traces.shape[1])
    for s in range(0, TRAIN_POOL, 1000):
        mean += np.asarray(traces[s:s + 1000], np.float64).sum(0)
    mean /= TRAIN_POOL

    pipe = FirmwareAESPipeline(KEY, elf_path=DEVICE_ELF, samples_per_cycle=15.6)
    ref_log = pipe.run_trace_simulation(P[0], max_instructions=0)["execution_log"]
    sbox = pipe.sbox_addr
    first_sb = next(e["start_cycle"] for e in ref_log for m in e["mem_events"]
                    if m["access"] == "READ" and sbox <= m["address"] < sbox + 256)
    sim = FullTraceSimulator(ref_log, first_sb)
    n = sim.n_total
    mean_ov = np.zeros(n); mean_ov[DATASET_OFFSET:DATASET_OFFSET + len(mean)] = mean

    sel = np.unique(np.linspace(0, len(test_idx) - 1, args.n).astype(int))     # 50 spread test plaintexts
    fmean = X_tr.mean(0)
    D_tr = (X_tr - fmean).astype(np.float64)
    Y_tr = np.asarray(traces[train_idx, dlo:dhi], np.float64) - mean[dlo:dhi]

    full_shared, r1_pred = {}, {}

    # ---------------- OURS: shared refit (fast) + leakage reconstructed from saved file
    print("Ours: shared + reconstructed leakage...", flush=True)
    sim.fit_shared(mean_ov, FIT_WIN)
    full_shared["Ours"] = sim.shared().astype(np.float32)
    saved = np.load(os.path.join("profiles", "data_leakage_v2.npz"), allow_pickle=True)
    ours = DataLeakageModel(ref_log, sim.pos, lags=LEAK_LAGS).prepare(D_tr, lo, hi)
    assert len(ours.w if ours.w is not None else []) == 0
    assert len(saved["w"]) == len(ours.blocks) * ours.nb, (len(saved["w"]), len(ours.blocks) * ours.nb)
    ours.w = saved["w"]
    r1_pred["Ours"] = np.stack([full_shared["Ours"][lo:hi] + ours.predict((X_te[i] - fmean), n, lo, hi)
                                for i in sel]).astype(np.float32)

    # ---------------- ABBY-style baseline (refit from cached features)
    print("ABBY-style baseline: shared + leakage...", flush=True)
    sb = SharedBaseline(ref_log, sim.pos, sim.n_cycles, sim.off, sim.spc, n, FIT_WIN)
    sb.fit(mean_ov, (np.arange(n) >= lo) & (np.arange(n) < hi))
    full_shared["ABBY-style"] = sb.predict().astype(np.float32)
    lk = LeakBaseline(ref_log, sim.pos, lo, hi, D_tr).fit(D_tr, Y_tr, np.ones(hi - lo, bool))
    r1_pred["ABBY-style"] = np.stack([full_shared["ABBY-style"][lo:hi] + lk.predict(X_te[i] - fmean)
                                      for i in sel]).astype(np.float32)

    # ---------------- ELMO published (refit generic pulses only; coefficients unchanged)
    print("ELMO published: shared + leakage...", flush=True)
    vbar = V_tr.mean(0).astype(np.float64)
    clock = stamp(n, sim.off + sim.spc * np.arange(sim.n_cycles))
    tr_v = stamp(n, sim.pos, vbar)
    rows = (np.arange(n) >= lo) & (np.arange(n) < hi)
    a_clk, a_v = 1.0, 1.0 / (np.std(vbar) + 1e-12)
    for _ in range(6):
        c0, hsh = fit_pulse(a_clk * clock + a_v * tr_v, mean_ov, rows)
        X = np.stack([np.ones(rows.sum()), conv_lag(clock, hsh)[rows], conv_lag(tr_v, hsh)[rows]], 1)
        c0, a_clk, a_v = ridge(X.T @ X, X.T @ mean_ov[rows], 1e-6)
    full_shared["ELMO"] = (c0 + conv_lag(a_clk * clock + a_v * tr_v, hsh)).astype(np.float32)
    # leak pulse
    L_tr = (V_tr - vbar).astype(np.float64)
    M = LAGS[-1] + 2; origin = lo - M; m = (hi - lo) + M + (-LAGS[0]) + 2
    selv = (sim.pos >= lo - LAGS[-1] - 2) & (sim.pos < hi - LAGS[0] + 2)
    pl = sim.pos[selv] - origin
    cut = lambda x: x[M:M + hi - lo]
    nb = BASIS.shape[1]; A = np.zeros((nb, nb)); b = np.zeros(nb)
    for l, yy in zip(L_tr, Y_tr):
        Xl = np.stack([cut(conv_lag(stamp(m, pl, l[selv]), BASIS[:, j])) for j in range(nb)], 1)
        A += Xl.T @ Xl; b += Xl.T @ yy
    h_l = BASIS @ ridge(A, b, 1e-3)
    L_te = (V_te - vbar).astype(np.float64)
    r1_pred["ELMO"] = np.stack([full_shared["ELMO"][lo:hi] + cut(conv_lag(stamp(m, pl, L_te[i][selv]), h_l))
                                for i in sel]).astype(np.float32)

    # ---------------- measured round-1 traces and metrics
    real = np.asarray(traces[test_idx[sel], dlo:dhi], np.float32)
    ptr = {k: per_trace_r(r1_pred[k].astype(np.float64), real.astype(np.float64)).astype(np.float32)
           for k in r1_pred}
    print("  mean per-trace r (round 1, 50 plaintexts): "
          + ", ".join(f"{k} {ptr[k].mean():.3f}" for k in ptr))

    comp = json.load(open(os.path.join(RESULTS_DIR, "baseline", "cycle_level_baseline.json")))["comparison"]
    lkv2 = json.load(open(os.path.join(RESULTS_DIR, "simulator", "leakage_v2.json")))
    elmoj = json.load(open(os.path.join(RESULTS_DIR, "baseline", "elmo_published.json")))

    np.savez_compressed(os.path.join(OUT_DIR, "demo_cache.npz"),
                        pt_index=test_idx[sel], pt_bytes=P[test_idx[sel]],
                        real_r1=real, overview=overview,
                        **{f"r1_{k}": v for k, v in r1_pred.items()},
                        **{f"full_{k}": v for k, v in full_shared.items()},
                        **{f"ptr_{k}": v for k, v in ptr.items()},
                        off=sim.off, spc=sim.spc, lo=lo, hi=hi, dataset_offset=DATASET_OFFSET,
                        first_sbox_dataset=2286)
    meta = {
        "models": list(r1_pred.keys()),
        "n_plaintexts": int(len(sel)),
        "window_dataset": [dlo, dhi],
        "standing_metrics": comp,
        "leakage_table": {op: {"real": lkv2["full_model"][op]["summary"]["real_mean_peak"],
                               "ours": lkv2["full_model"][op]["summary"]["syn_mean_peak"],
                               "abby": next(c["baseline"] for c in comp if c["metric"] == f"{op} CPA peak |r|"),
                               "elmo": elmoj["leakage"]["ops"][op]["summary"]["syn_mean_peak"]}
                          for op in ("ARK0", "SB", "MC", "ARK1")},
        "mean_per_trace_r": {k: float(ptr[k].mean()) for k in ptr},
        "rounds2_10_r2": {"ELMO": elmoj["shared"]["rounds2_10_mean"]["r2"],
                          "ABBY-style": comp[0]["baseline"], "Ours": comp[0]["ours"]},
        "key_hex": KEY.tobytes().hex().upper(),
    }
    json.dump(meta, open(os.path.join(OUT_DIR, "demo_meta.json"), "w"), indent=2)
    print(f"Saved results/demo/demo_cache.npz + demo_meta.json ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
