"""
Step 4: ABBY/ELMO-style baseline, refitted on our data with the same protocol as our model.

Baseline idea (ELMO: linear model per instruction; ABBY: instruction triplet + operand data):
every executed instruction gets ONE value

    shared value  v_e = sum_k beta_k * F_e,k          F = one-hot(current mnemonic group),
                                                          one-hot(previous class), one-hot(next class)
    leakage value l_e = sum_f gamma_{g(e),f} * d_e,f  d = deviation of the 5 switching features,
                                                          one scalar per (mnemonic group, feature)

and the trace is made by placing ONE generic pulse at every instruction:

    trace(t) = c + b_clk * sum_cycles h(t - s_c) + sum_e v_e h(t - p_e) + sum_e l_e h_leak(t - p_e)

h and h_leak are learned (alternating least squares) with the same wide lag range as our model
(-90..150 samples), so the baseline is not handicapped on timing. Everything else is identical
to our model: firmware, emulator, uniform clock, training traces (same 1500), test traces
(6000-6999), rounds 2-10 of the overview never used, same CPA comparison, same leave-MC-out.

Difference under test: one value per instruction with a generic pulse (baseline) versus a learned
pulse shape per instruction group (ours).

Run from the project root (after build_and_test_leakage_v2.py, which creates the feature cache):
    python -u scripts/baseline/cycle_level_baseline.py
"""
import json
import os
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import numpy as np
from scipy.signal import oaconvolve

from framework.firmware.firmware_aes_pipeline import FirmwareAESPipeline
from framework.firmware.firmware_image import load_firmware
from framework.paths import TRACES_PATH, PLAINTEXTS_PATH, RESULTS_DIR
from framework.waveform.full_trace_simulator import (FullTraceSimulator, DATASET_OFFSET, FIRST_SBOX_OVERVIEW,
                                                      ROUND_PERIOD, stamp, shared_group)
from framework.waveform.data_leakage_model import leakage_group, FEATURES
from framework.waveform.trace_synthesizer import instruction_class, INSTRUCTION_CLASSES
from scripts.match_firmware_build import intermediates
from scripts.simulator.round1_leakage_test import round_key1, compare, summarize

KEY = np.frombuffer(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"), dtype=np.uint8)
DEVICE_ELF = os.path.join("target_firmware", "build", "tiny_aes_m0_device.elf")
OUT_DIR = os.path.join(RESULTS_DIR, "baseline")
FIT_WIN = (10150, 24850)
TRAIN_POOL = 6000
LAGS = np.arange(-90, 151)
STEP = 4
CENTERS = np.arange(LAGS[0], LAGS[-1] + 1, STEP)
BASIS = np.maximum(0, 1 - np.abs(LAGS[:, None] - CENTERS[None, :]) / STEP)     # (L, nb)


def conv_lag(train, kernel):
    """y[t] = sum_L kernel[L] train[t - L] for L in LAGS."""
    n = len(train)
    full = oaconvolve(train, kernel)
    return full[-LAGS[0]: -LAGS[0] + n]


def ridge(A, b, alpha):
    lam = alpha * np.trace(A) / len(A)
    return np.linalg.solve(A + lam * np.eye(len(A)), b)


def r2(p, y):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


# ----------------------------------------------------------------------------- shared part
class SharedBaseline:
    """trace = c + b_clk*clock*h + sum_e (F_e . beta) h(t - p_e), h learned (ALS)."""

    def __init__(self, ref_log, pos, n_cycles, off, spc, n, fit_win, min_count=20):
        self.n = n
        cls = [instruction_class(e) for e in ref_log]
        grp = np.array([shared_group(e) for e in ref_log])
        in_win = (pos >= fit_win[0]) & (pos < fit_win[1])
        u, c = np.unique(grp[in_win], return_counts=True)
        groups = sorted(u[c >= min_count].tolist())
        grp = np.where(np.isin(grp, groups), grp, "other")
        cur = groups + ["other"]
        F = [(grp == g).astype(float) for g in cur]
        prev = np.array(["start"] + cls[:-1]); nxt = np.array(cls[1:] + ["end"])
        F += [(prev == c_).astype(float) for c_ in INSTRUCTION_CLASSES]
        F += [(nxt == c_).astype(float) for c_ in INSTRUCTION_CLASSES]
        self.F = np.stack(F, 1)                                   # (E, K)
        self.names = cur + [f"prev_{c_}" for c_ in INSTRUCTION_CLASSES] + [f"next_{c_}" for c_ in INSTRUCTION_CLASSES]
        self.pos = pos
        self.clock = stamp(n, off + spc * np.arange(n_cycles))
        self.trains = [stamp(n, pos, self.F[:, k]) for k in range(self.F.shape[1])]

    def fit(self, y, rows, iters=6, alpha=1e-3):
        """rows: boolean mask of samples used for fitting."""
        # init h: one pulse for every instruction (all weights 1)
        allev = stamp(self.n, self.pos)
        h = self._fit_h([allev, self.clock], [1.0, 1.0], y, rows, alpha)
        for _ in range(iters):
            cols = [np.ones(rows.sum())] + [conv_lag(tr, h)[rows] for tr in [self.clock] + self.trains]
            X = np.stack(cols, 1)
            coef = ridge(X.T @ X, X.T @ y[rows], alpha)
            self.c, self.b_clk, self.beta = coef[0], coef[1], coef[2:]
            v = self.F @ self.beta
            h = self._fit_h([stamp(self.n, self.pos, v), self.clock], [1.0, self.b_clk], y - self.c, rows, alpha)
        self.h = h
        return self

    def _fit_h(self, trains, scales, y, rows, alpha):
        tot = sum(s * t for s, t in zip(scales, trains))
        X = np.stack([conv_lag(tot, BASIS[:, j])[rows] for j in range(BASIS.shape[1])], 1)
        X = np.hstack([np.ones((rows.sum(), 1)), X])
        w = ridge(X.T @ X, X.T @ y[rows], alpha)
        self.c = w[0]
        return BASIS @ w[1:]

    def predict(self):
        v = self.F @ self.beta
        return self.c + conv_lag(self.b_clk * self.clock + stamp(self.n, self.pos, v), self.h)


# ----------------------------------------------------------------------------- leakage part
class LeakBaseline:
    """data_i(t) = sum_e (sum_f gamma_{g(e),f} d_ief) h_leak(t - p_e), h_leak learned (ALS)."""

    def __init__(self, ref_log, pos, lo, hi, D_ref, min_group=8):
        sel = (pos >= lo - LAGS[-1] - 2) & (pos < hi - LAGS[0] + 2)
        raw = np.array([leakage_group(e) for e in ref_log])
        clsg = np.array(["cls:" + instruction_class(e) for e in ref_log])
        u, c = np.unique(raw[sel], return_counts=True)
        g = np.where(np.isin(raw, u[c >= min_group]), raw, clsg)
        varying = D_ref.std(0) > 1e-9
        self.blocks = []
        for gg in sorted(set(g[sel])):
            for f in range(len(FEATURES)):
                if np.any(varying[(g == gg) & sel, f]):
                    self.blocks.append((gg, f))
        self.g, self.pos, self.sel = g, pos, sel
        self.lo, self.hi = lo, hi
        self.M = LAGS[-1] + 2
        self.origin = lo - self.M
        self.m = (hi - lo) + self.M + (-LAGS[0]) + 2
        self.p_local = pos - self.origin
        self.idx = [np.flatnonzero((g == gg) & sel) for gg, _ in self.blocks]

    def _local_trains(self, d):
        return [stamp(self.m, self.p_local[ix], d[ix, f]) for ix, (_, f) in zip(self.idx, self.blocks)]

    def _cut(self, x):
        return x[self.M:self.M + self.hi - self.lo]

    def fit(self, D, Y, mask, iters=4, alpha=1e-3):
        # init h_leak: generic pulse from the existing (wide) shared basis -> start with a delta-like bump
        h = np.exp(-0.5 * ((LAGS - 10) / 15.0) ** 2)
        for it in range(iters):
            # gamma given h
            K = len(self.blocks)
            A = np.zeros((K, K)); b = np.zeros(K)
            for d, y in zip(D, Y):
                X = np.stack([self._cut(conv_lag(tr, h)) for tr in self._local_trains(d)], 1)[mask]
                A += X.T @ X; b += X.T @ y[mask]
            gamma = ridge(A, b, alpha)
            # h given gamma
            nb = BASIS.shape[1]
            A = np.zeros((nb, nb)); b = np.zeros(nb)
            for d, y in zip(D, Y):
                tot = sum(gm * tr for gm, tr in zip(gamma, self._local_trains(d)))
                X = np.stack([self._cut(conv_lag(tot, BASIS[:, j])) for j in range(nb)], 1)[mask]
                A += X.T @ X; b += X.T @ y[mask]
            wh = ridge(A, b, alpha)
            scale = np.max(np.abs(BASIS @ wh)) + 1e-30
            h = (BASIS @ wh) / scale                       # keep h normalised, scale goes into gamma
            print(f"    ALS iteration {it + 1}/{iters}", flush=True)
        # final gamma with final h
        K = len(self.blocks)
        A = np.zeros((K, K)); b = np.zeros(K)
        for d, y in zip(D, Y):
            X = np.stack([self._cut(conv_lag(tr, h)) for tr in self._local_trains(d)], 1)[mask]
            A += X.T @ X; b += X.T @ y[mask]
        self.gamma = ridge(A, b, alpha)
        self.h = h
        return self

    def predict(self, d):
        tot = sum(gm * tr for gm, tr in zip(self.gamma, self._local_trains(d)))
        return self._cut(conv_lag(tot, self.h))


def noise_from(res, n_fft=512, taps=129):
    segs = [r[s:s + n_fft] for r in res for s in range(0, len(r) - n_fft + 1, n_fft // 2)]
    win = np.hanning(n_fft)
    psd = np.mean([np.abs(np.fft.rfft((x - x.mean()) * win)) ** 2 for x in segs], axis=0)
    k = np.fft.fftshift(np.fft.irfft(np.sqrt(psd), n_fft))
    k = k[n_fft // 2 - taps // 2: n_fft // 2 + taps // 2 + 1] * np.hanning(taps + 2)[1:-1]
    return k / np.sqrt(np.sum(k ** 2)), float(np.std(res))


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(PLAINTEXTS_PATH) as f:
        P = np.array([list(bytes.fromhex(l.strip())) for l in f if l.strip()], dtype=np.uint8)
    traces = np.load(TRACES_PATH, mmap_mode="r")
    c = np.load(os.path.join(RESULTS_DIR, "simulator", "emulated_features_v2.npz"))
    X_tr, X_te, train_idx, test_idx = c["train"], c["test"], c["train_idx"], c["test_idx"]

    pipe = FirmwareAESPipeline(KEY, elf_path=DEVICE_ELF, samples_per_cycle=15.6)
    ref_log = pipe.run_trace_simulation(P[0], max_instructions=0)["execution_log"]
    sbox = pipe.sbox_addr
    first_sb = next(e["start_cycle"] for e in ref_log for m in e["mem_events"]
                    if m["access"] == "READ" and sbox <= m["address"] < sbox + 256)
    sim = FullTraceSimulator(ref_log, first_sb)            # same timing as our model
    n = sim.n_total
    lo, hi = FIT_WIN
    dlo, dhi = lo - DATASET_OFFSET, hi - DATASET_OFFSET

    mean = np.zeros(traces.shape[1])
    for s in range(0, TRAIN_POOL, 1000):
        mean += np.asarray(traces[s:s + 1000], np.float64).sum(0)
    mean /= TRAIN_POOL
    y = np.zeros(n); y[DATASET_OFFSET:DATASET_OFFSET + len(mean)] = mean
    overview = np.load(os.path.join("data", "overview_trace.npy")).astype(float)

    # ---------------- shared waveform: round-1 held-out blocks, then rounds 2-10
    print("Baseline shared waveform (one value per instruction, one generic pulse)...", flush=True)
    win = np.zeros(n, bool); win[lo:hi] = True
    blk = ((np.arange(n) - lo) // 500) % 2 == 0
    sb_model = SharedBaseline(ref_log, sim.pos, sim.n_cycles, sim.off, sim.spc, n, FIT_WIN)
    sb_model.fit(y, win & blk)
    p = sb_model.predict()
    held = r2(p[win & ~blk], y[win & ~blk])
    sb_model.fit(y, win)
    p = sb_model.predict()
    end = int(sim.off + sim.spc * sim.n_cycles) + 50
    rounds = []
    for r in range(10):
        s0 = int(FIRST_SBOX_OVERVIEW - 4300 + r * ROUND_PERIOD)
        s1 = s0 + ROUND_PERIOD if r < 9 else end
        rounds.append({"round": r + 1, "r": float(np.corrcoef(p[s0:s1], overview[s0:s1])[0, 1]),
                       "r2": r2(p[s0:s1], overview[s0:s1])})
    m_r = float(np.mean([x["r"] for x in rounds[1:]])); m_r2 = float(np.mean([x["r2"] for x in rounds[1:]]))
    print(f"  round-1 held-out blocks R2 = {held:.3f}; rounds 2-10: r = {m_r:.3f}, R2 = {m_r2:.3f}")

    # ---------------- leakage
    fmean = X_tr.mean(0)
    D_tr = (X_tr - fmean).astype(np.float64); D_te = (X_te - fmean).astype(np.float64)
    Y_tr = np.asarray(traces[train_idx, dlo:dhi], np.float64) - mean[dlo:dhi]
    Y_te = np.asarray(traces[test_idx, dlo:dhi], np.float64) - mean[dlo:dhi]
    print("Baseline leakage model (one scalar per group x feature, one generic leak pulse)...", flush=True)
    lk = LeakBaseline(ref_log, sim.pos, lo, hi, D_tr).fit(D_tr, Y_tr, np.ones(hi - lo, bool))
    print(f"  {len(lk.blocks)} leakage coefficients")
    pred_te = np.stack([lk.predict(d) for d in D_te])
    ve = float(1 - np.sum((Y_te - pred_te) ** 2) / np.sum(Y_te ** 2))
    per_sample = 1 - np.sum((Y_te - pred_te) ** 2, 0) / np.sum(Y_te ** 2, 0)
    print(f"  held-out: explains {ve * 100:.2f}% of trace-to-trace variance (best sample {per_sample.max() * 100:.1f}%)")
    res = np.stack([Y_tr[i] - lk.predict(D_tr[i]) for i in range(300)])
    nk, nstd = noise_from(res)
    shared = p

    def synth(model, seed):
        rng = np.random.default_rng(seed)
        out = []
        for d in D_te:
            w = rng.normal(0, 1, (hi - lo) + len(nk) - 1)
            out.append(shared[lo:hi] + model.predict(d) + oaconvolve(w, nk, mode="valid")[:hi - lo] * nstd)
        return np.stack(out)

    Pt = P[test_idx]
    ark0, sbv, mc = intermediates(Pt)
    ops = {"ARK0": ark0, "SB": sbv, "MC": mc, "ARK1": mc ^ round_key1(KEY)[None, :]}
    real = np.asarray(traces[test_idx, dlo:dhi], np.float64)
    syn = synth(lk, 7)
    print("Round-1 per-operation leakage (baseline):")
    res_ops = {name: {"summary": summarize(name, compare(name, v, real, syn, lo)[0])} for name, v in ops.items()}

    img = load_firmware(DEVICE_ELF)
    xt = img.symbols["xtime"]
    in_r1 = (sim.pos >= lo) & (sim.pos < hi)
    is_xt = np.array([xt.address <= (e["address"] & ~1) < xt.address + xt.size for e in ref_log])
    mc_pos = sim.pos[in_r1 & is_xt]
    mc_lo, mc_hi = int(mc_pos.min()) - 150, int(mc_pos.max()) + 150
    mask = np.ones(hi - lo, bool); mask[mc_lo - lo:mc_hi - lo] = False
    print("Leave-MixColumns-out (baseline)...", flush=True)
    lk_lo = LeakBaseline(ref_log, sim.pos, lo, hi, D_tr).fit(D_tr, Y_tr, mask)
    syn_lo = synth(lk_lo, 7)
    res_lo = {name: {"summary": summarize(name, compare(name, ops[name], real, syn_lo, lo)[0])} for name in ("MC", "SB")}

    # ---------------- comparison table with our model
    ours_w = json.load(open(os.path.join(RESULTS_DIR, "timing", "full_trace_model_v2.json")))
    ours_l = json.load(open(os.path.join(RESULTS_DIR, "simulator", "leakage_v2.json")))
    rows = [
        ("Rounds 2-10 waveform R2", m_r2, ours_w["rounds2_10_mean"]["r2"], None),
        ("Rounds 2-10 waveform r", m_r, ours_w["rounds2_10_mean"]["r"], None),
        ("Round-1 held-out R2 (mean trace)", held, ours_w["selected"]["heldout_r2"], None),
        ("Trace-to-trace variance explained", ve, ours_l["heldout_variance_explained"], None),
        ("Best-sample variance explained", float(per_sample.max()), ours_l["heldout_best_sample"], None),
    ]
    for name in ("ARK0", "SB", "MC", "ARK1"):
        rows.append((f"{name} CPA peak |r|", res_ops[name]["summary"]["syn_mean_peak"],
                     ours_l["full_model"][name]["summary"]["syn_mean_peak"],
                     ours_l["full_model"][name]["summary"]["real_mean_peak"]))
        rows.append((f"{name} CPA-curve similarity", res_ops[name]["summary"]["curve_similarity"],
                     ours_l["full_model"][name]["summary"]["curve_similarity"], None))
    rows.append(("Leave-MC-out: MC CPA peak |r|", res_lo["MC"]["summary"]["syn_mean_peak"],
                 ours_l["leave_mixcolumns_out"]["MC"]["summary"]["syn_mean_peak"],
                 ours_l["leave_mixcolumns_out"]["MC"]["summary"]["real_mean_peak"]))
    print(f"\n{'metric':40s}{'baseline':>10}{'ours':>10}{'real':>10}")
    for name, b, o, rl in rows:
        print(f"{name:40s}{b:>10.3f}{o:>10.3f}{'' if rl is None else f'{rl:.3f}':>10}")

    with open(os.path.join(OUT_DIR, "cycle_level_baseline.json"), "w") as f:
        json.dump({"description": "ABBY/ELMO-style refit: one value per instruction, one generic learned pulse",
                   "shared": {"round1_heldout_r2": held, "rounds": rounds, "rounds2_10_mean": {"r": m_r, "r2": m_r2},
                              "n_coefficients": int(len(sb_model.beta) + 2)},
                   "leakage": {"n_coefficients": len(lk.blocks), "heldout_variance_explained": ve,
                               "heldout_best_sample": float(per_sample.max()), "ops": res_ops,
                               "leave_mixcolumns_out": res_lo},
                   "comparison": [{"metric": a, "baseline": b, "ours": o, "real": rl} for a, b, o, rl in rows],
                   "seconds": time.time() - t0}, f, indent=2)
    np.save(os.path.join(OUT_DIR, "baseline_kernels.npy"), np.stack([sb_model.h, lk.h]))
    print(f"Saved results/baseline/cycle_level_baseline.json ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
