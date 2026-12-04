"""
Full-trace model v2: smooth long kernels + pipeline context, same honest protocol as v1.

Changes vs full_trace_model.py (v1):
  * kernels are expanded in a smooth basis (overlapping triangles every `step` samples), so
    pulses can be long (RLC ringing) without one free weight per lag -> less overfitting;
  * optional pipeline context: an extra impulse train for every (previous group -> current
    group) pair, i.e. the pulse of an instruction may depend on its predecessor;
  * optional finer groups (S-box loads separated from other flash loads).

Timing is unchanged (emulator cycles, one clock = 16608/1063 samples/cycle, first round-1
S-box lookup at overview sample 12286).

Protocol: all choices are made on round 1 only (fit on even 500-sample blocks of the
dataset-mean window, score odd blocks). The chosen configuration is refitted on the whole
round-1 window and then scored on rounds 2-10 of overview_trace, which are never used.

Run from the project root:  python scripts/timing/full_trace_model_v2.py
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from framework.firmware.firmware_aes_pipeline import FirmwareAESPipeline
from framework.paths import TRACES_PATH, PLAINTEXTS_PATH, RESULTS_DIR
from framework.waveform.trace_synthesizer import instruction_class
from scripts.timing.full_trace_model import stamp, r2

KEY = np.frombuffer(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"), dtype=np.uint8)
DEVICE_ELF = os.path.join("target_firmware", "build", "tiny_aes_m0_device.elf")
OVERVIEW_OFFSET = 10000
FIRST_SBOX = 12286
ROUND_PERIOD = 16608
FIT_WIN = (10150, 24850)
OUT_DIR = os.path.join(RESULTS_DIR, "timing")
MIN_COUNT = 20                      # events in the round-1 window needed for an own kernel


# ------------------------------------------------------------------------- grouping
def group_of(e, sbox, fine):
    m = e["mnemonic"].split(".")[0]
    cls = instruction_class(e)
    if fine and cls == "load_flash":
        if any(sbox <= x["address"] < sbox + 256 for x in e["mem_events"] if x["access"] == "READ"):
            return f"{m}@sbox"
    if cls in ("load_ram", "load_flash", "store"):
        return f"{m}@{cls}"
    if cls in ("branch_taken", "branch_not_taken"):
        return f"{m}@{cls}"
    return m


# ------------------------------------------------------------------------- basis kernels
def basis(lag_lo, lag_hi, step):
    """Overlapping triangles (linear interpolation basis) on [lag_lo, lag_hi]."""
    lags = np.arange(lag_lo, lag_hi + 1)
    centers = np.arange(lag_lo, lag_hi + 1, step)
    B = np.maximum(0, 1 - np.abs(lags[:, None] - centers[None, :]) / step)
    return lags, B                                   # (L, n_basis)


def conv_lag(train, kernel, lags):
    """y[t] = sum_L kernel[L] * train[t - L]  for L in lags (same length as train)."""
    n = len(train)
    full = oaconvolve(train, kernel)                 # index i <-> lag lags[0] + ...
    if lags[0] < 0:
        return full[-lags[0]: -lags[0] + n]
    return np.r_[np.zeros(lags[0]), full][:n]


def make_trains(n, log, starts, c2s, sbox, fine, context, win):
    """Impulse trains (full overview length): clock, one per group, optional context pairs."""
    n_cyc = int(log[-1]["cumulative_cycle"])
    g = np.array([group_of(e, sbox, fine) for e in log])
    pos = c2s(starts)
    in_win = (pos >= win[0]) & (pos < win[1])
    u, cnt = np.unique(g[in_win], return_counts=True)
    groups = sorted(u[cnt >= MIN_COUNT].tolist())
    trains = {"clock": stamp(n, c2s(np.arange(n_cyc)))}
    for k in groups:
        trains[k] = stamp(n, pos[g == k])
    rest = ~np.isin(g, groups)
    if rest.any():
        trains["other"] = stamp(n, pos[rest])
    if context:
        cls = np.array([instruction_class(e) for e in log])
        prev = np.concatenate([["start"], cls[:-1]])
        pair = np.array([f"{a}>{b}" for a, b in zip(prev, cls)])
        up, pc = np.unique(pair[in_win], return_counts=True)
        for p in up[pc >= MIN_COUNT]:
            trains["ctx:" + p] = stamp(n, pos[pair == p])
    return trains


def window_design(trains, lags, B, lo, hi):
    """Regressors on [lo, hi) only: each train filtered by each basis kernel."""
    cols = [np.ones((hi - lo, 1))]
    for tr in trains.values():
        cols.append(np.stack([conv_lag(tr, B[:, j], lags)[lo:hi] for j in range(B.shape[1])], 1))
    return np.hstack(cols)


def predict(trains, w, lags, B, n):
    out = np.full(n, w[0])
    nb = B.shape[1]
    for i, tr in enumerate(trains.values()):
        kernel = B @ w[1 + i * nb: 1 + (i + 1) * nb]
        out += conv_lag(tr, kernel, lags)
    return out


def ridge(X, y, alpha):
    XtX = X.T.astype(np.float64) @ X
    lam = alpha * np.trace(XtX) / len(XtX)
    return np.linalg.solve(XtX + lam * np.eye(len(XtX)), X.T.astype(np.float64) @ y)


def main():
    t0 = time.time()
    traces = np.load(TRACES_PATH, mmap_mode="r")
    mean = np.zeros(traces.shape[1])
    for s in range(0, traces.shape[0], 1000):
        mean += np.asarray(traces[s:s + 1000], np.float64).sum(0)
    mean /= traces.shape[0]
    overview = np.load(os.path.join("data", "overview_trace.npy")).astype(float)
    n = len(overview)
    y = np.zeros(n); y[OVERVIEW_OFFSET:OVERVIEW_OFFSET + len(mean)] = mean
    lo, hi = FIT_WIN
    blk = ((np.arange(lo, hi) - lo) // 500) % 2 == 0

    pipe = FirmwareAESPipeline(KEY, elf_path=DEVICE_ELF, samples_per_cycle=15.6)
    with open(PLAINTEXTS_PATH) as f:
        P0 = np.array(list(bytes.fromhex(f.readline().strip())), dtype=np.uint8)
    log = pipe.run_trace_simulation(P0, max_instructions=0)["execution_log"]
    sbox = pipe.sbox_addr
    starts = np.array([e["start_cycle"] for e in log], float)
    first_sb = next(e["start_cycle"] for e in log for m in e["mem_events"]
                    if m["access"] == "READ" and sbox <= m["address"] < sbox + 256)
    spc = ROUND_PERIOD / 1063.0
    off = FIRST_SBOX - spc * first_sb - 2.0          # -2: v1 offset scan on round 1
    c2s = lambda c: off + spc * np.asarray(c, float)

    configs = []
    grid = [(fine, ctx, lag_hi, step, alpha)
            for fine in (False, True) for ctx in (False, True)
            for lag_hi, step in ((56, 2), (150, 4), (250, 6))
            for alpha in (1e-3, 1e-2, 1e-1)]
    cache = {}
    print(f"{'fine':>5}{'ctx':>5}{'lags':>8}{'step':>5}{'alpha':>7}{'cols':>7}{'held-out R2':>13}")
    for fine, ctx, lag_hi, step, alpha in grid:
        key = (fine, ctx, lag_hi, step)
        if key not in cache:
            lags, B = basis(-10, lag_hi, step)
            tr = make_trains(n, log, starts, c2s, sbox, fine, ctx, (lo, hi))
            cache = {key: window_design(tr, lags, B, lo, hi)}
        Xw = cache[key]
        w = ridge(Xw[blk], y[lo:hi][blk], alpha)
        s = r2(Xw[~blk] @ w, y[lo:hi][~blk])
        configs.append({"fine": fine, "context": ctx, "lag_hi": lag_hi, "step": step, "alpha": alpha,
                        "n_cols": int(Xw.shape[1]), "heldout_r2": s})
        print(f"{str(fine):>5}{str(ctx):>5}{lag_hi:>8}{step:>5}{alpha:>7g}{Xw.shape[1]:>7}{s:>13.3f}")
    best = max(configs, key=lambda c: c["heldout_r2"])
    print(f"\nSelected on round 1: {best}")

    # ---- refit on the whole round-1 window, predict all 10 rounds
    lags, B = basis(-10, best["lag_hi"], best["step"])
    trains_d = make_trains(n, log, starts, c2s, sbox, best["fine"], best["context"], (lo, hi))
    Xw = window_design(trains_d, lags, B, lo, hi)
    w = ridge(Xw, y[lo:hi], best["alpha"])
    pred = predict(trains_d, w, lags, B, n)
    trains = list(trains_d)
    assert np.allclose(pred[lo:hi], Xw @ w, atol=1e-9), "prediction/design mismatch"

    v1 = json.load(open(os.path.join(OUT_DIR, "full_trace_model.json")))
    rounds = []
    print(f"\n{'round':>6}{'r':>8}{'R2':>8}{'v1 R2':>8}")
    end = int(off + spc * log[-1]["cumulative_cycle"]) + 50
    for r in range(10):
        s0 = int(FIRST_SBOX - 4300 + r * ROUND_PERIOD)
        s1 = s0 + ROUND_PERIOD if r < 9 else end
        rr, rq = float(np.corrcoef(pred[s0:s1], overview[s0:s1])[0, 1]), r2(pred[s0:s1], overview[s0:s1])
        rounds.append({"round": r + 1, "start": s0, "end": s1, "r": rr, "r2": rq})
        print(f"{r + 1:>6}{rr:>8.3f}{rq:>8.3f}{v1['rounds'][r]['r2']:>8.3f}")
    e0 = int(FIRST_SBOX - 4300)
    tot = {"r": float(np.corrcoef(pred[e0:end], overview[e0:end])[0, 1]), "r2": r2(pred[e0:end], overview[e0:end])}
    m2 = np.mean([x["r2"] for x in rounds[1:]]); mr = np.mean([x["r"] for x in rounds[1:]])
    print(f"Whole encryption r = {tot['r']:.3f}, R2 = {tot['r2']:.3f} | rounds 2-10 mean r = {mr:.3f}, "
          f"R2 = {m2:.3f} (v1: R2 {np.mean([x['r2'] for x in v1['rounds'][1:]]):.3f})")

    # MixColumns sub-window check (round 9), the weak spot of v1
    mc0 = 18800 + 8 * ROUND_PERIOD
    print(f"Round-9 MixColumns window R2: {r2(pred[mc0:mc0 + 4000], overview[mc0:mc0 + 4000]):.3f}")

    np.save(os.path.join(OUT_DIR, "full_trace_prediction_v2.npy"), pred.astype(np.float32))
    with open(os.path.join(OUT_DIR, "full_trace_model_v2.json"), "w") as f:
        json.dump({"selected": best, "grid": configs, "trains": trains, "rounds": rounds,
                   "whole_encryption": tot, "rounds2_10_mean": {"r": mr, "r2": m2}}, f, indent=2)

    pv1 = np.load(os.path.join(OUT_DIR, "full_trace_prediction.npy"))
    fig, ax = plt.subplots(3, 1, figsize=(16, 10))
    for a, (s0, t) in zip(ax, [(12000 + 5 * ROUND_PERIOD, "round 6 SubBytes (unseen)"),
                               (mc0, "round 9 MixColumns (unseen)"),
                               (FIRST_SBOX - 4300 + 9 * ROUND_PERIOD, "round 10 start (unseen)")]):
        xs = np.arange(s0, s0 + 1200)
        a.plot(xs, overview[s0:s0 + 1200], lw=0.8, label="measured", color="k")
        a.plot(xs, pv1[s0:s0 + 1200], lw=0.6, label="v1", alpha=0.6)
        a.plot(xs, pred[s0:s0 + 1200], lw=0.8, label="v2")
        a.set_title(t); a.legend(loc="upper right", fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "full_trace_model_v2.png"), dpi=90)
    print(f"Saved results/timing/full_trace_model_v2.* ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
