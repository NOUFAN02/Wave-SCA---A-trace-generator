"""
Full-encryption waveform model with emulator timing + one uniform clock.

Timing (no anchors from rounds 2-10):
    sample(cycle) = off + spc * cycle,   spc = 16608 / 1063 (round period / emulated cycles
    per round), off pins the first round-1 S-box lookup at overview sample 12286.
    A small offset scan (+-8 samples) is done on round-1 held-out blocks only.

Waveform: mean(t) = c + sum_g (train_g * h_g)(t)   (linear, fitted by ridge on round 1)
    trains: one per CPU clock cycle, one per instruction group (class or mnemonic).

Model selection uses ONLY the round-1 dataset window (fit on even 500-sample blocks, score
odd blocks). The selected model is refitted on the whole round-1 window and then predicts the
overview trace for all ten rounds; rounds 2-10 are an out-of-sample test.

Run from the project root:  python scripts/timing/full_trace_model.py
"""
import json
import os
import sys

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

KEY = np.frombuffer(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"), dtype=np.uint8)
DEVICE_ELF = os.path.join("target_firmware", "build", "tiny_aes_m0_device.elf")
OVERVIEW_OFFSET = 10000
FIRST_SBOX = 12286
ROUND_PERIOD = 16608
FIT_WIN = (10150, 24850)
OUT_DIR = os.path.join(RESULTS_DIR, "timing")


def stamp(n, pos):
    x = np.zeros(n)
    pos = np.asarray(pos, float)
    fl = np.floor(pos).astype(int); fr = pos - fl
    for p, v in ((fl, 1 - fr), (fl + 1, fr)):
        ok = (p >= 0) & (p < n)
        np.add.at(x, p[ok], v[ok])
    return x


def group_of(e, scheme):
    if scheme == "class":
        return instruction_class(e)
    m = e["mnemonic"].split(".")[0]
    cls = instruction_class(e)
    if cls in ("load_ram", "load_flash", "store"):
        return f"{m}@{cls}"                  # e.g. ldrb@load_flash (S-box) vs ldrb@load_ram
    return m


def make_trains(n, log, c2s, scheme, groups=None):
    starts = np.array([e["start_cycle"] for e in log], float)
    n_cyc = int(log[-1]["cumulative_cycle"])
    g = np.array([group_of(e, scheme) for e in log])
    if groups is None:
        u, cnt = np.unique(g, return_counts=True)
        groups = sorted(u[cnt >= 20].tolist())
    trains = {"clock": stamp(n, c2s(np.arange(n_cyc)))}
    pos = c2s(starts)
    for k in groups:
        trains[k] = stamp(n, pos[g == k])
    rest = ~np.isin(g, groups)
    if rest.any():
        trains["other"] = stamp(n, pos[rest])
    return trains, groups


def design(trains, lags, lo, hi):
    cols = [np.ones(hi - lo)]
    for tr in trains.values():
        for L in lags:
            cols.append(tr[lo - L:hi - L])
    return np.stack(cols, 1)


def ridge(X, y, alpha):
    XtX = X.T @ X
    lam = alpha * np.trace(XtX) / len(XtX)
    return np.linalg.solve(XtX + lam * np.eye(len(XtX)), X.T @ y)


def predict(trains, lags, w, n):
    out = np.full(n, w[0])
    i = 1
    for tr in trains.values():
        k = np.zeros(lags[-1] - lags[0] + 1)
        k[lags - lags[0]] = w[i:i + len(lags)]
        full = oaconvolve(tr, k)
        out += full[-lags[0]: -lags[0] + n] if lags[0] < 0 else np.r_[np.zeros(lags[0]), full][:n]
        i += len(lags)
    return out


def r2(p, y):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def main():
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
    first_sb = next(e["start_cycle"] for e in log for m in e["mem_events"]
                    if m["access"] == "READ" and sbox <= m["address"] < sbox + 256)
    spc = ROUND_PERIOD / 1063.0
    print(f"{len(log)} instructions; spc = {spc:.4f}; first S-box at cycle {first_sb}")

    def evaluate(scheme, lags, alpha, shift):
        off = FIRST_SBOX - spc * first_sb + shift
        c2s = lambda c: off + spc * np.asarray(c, float)
        trains, groups = make_trains(n, log, c2s, scheme)
        X = design(trains, lags, lo, hi)
        w = ridge(X[blk], y[lo:hi][blk], alpha)
        return r2(X[~blk] @ w, y[lo:hi][~blk]), trains, groups, X

    # --- model selection on round 1 only
    configs = []
    for scheme in ("class", "mnemonic"):
        for lag_hi in (56, 120, 200):
            for alpha in (1e-4, 1e-3, 1e-2):
                lags = np.arange(-10, lag_hi)
                s, *_ = evaluate(scheme, lags, alpha, 0.0)
                configs.append((s, scheme, lag_hi, alpha))
                print(f"  {scheme:9s} lags -10..{lag_hi:<4d} alpha {alpha:g}: held-out R2 {s:.3f}")
    configs.sort(reverse=True)
    _, scheme, lag_hi, alpha = configs[0]
    lags = np.arange(-10, lag_hi)
    shifts = np.arange(-8, 9, 1.0)
    sc = [evaluate(scheme, lags, alpha, s)[0] for s in shifts]
    shift = float(shifts[int(np.argmax(sc))])
    print(f"Selected: {scheme}, lags -10..{lag_hi}, alpha {alpha:g}; offset scan best shift {shift:+.0f} "
          f"(R2 {max(sc):.3f}; at 0: {sc[8]:.3f})")

    # --- refit on the whole round-1 window, predict all ten rounds of the overview trace
    held, trains, groups, X = evaluate(scheme, lags, alpha, shift)
    w = ridge(X, y[lo:hi], alpha)
    pred = predict(trains, lags, w, n)
    print(f"Round-1 window fit R2 (in-sample) {r2(pred[lo:hi], y[lo:hi]):.3f}; held-out blocks {held:.3f}")
    print(f"Ceiling: overview vs dataset mean on round-1 window r = "
          f"{np.corrcoef(overview[lo:hi], y[lo:hi])[0, 1]:.4f}")

    rounds = []
    print(f"\n{'round':>6}{'samples':>18}{'r':>8}{'R2':>8}")
    for r in range(10):
        s0 = int(FIRST_SBOX - 4300 + r * ROUND_PERIOD)
        s1 = s0 + ROUND_PERIOD if r < 9 else int(FIRST_SBOX - spc * first_sb + spc * log[-1]["cumulative_cycle"]) + 50
        rr, rq = float(np.corrcoef(pred[s0:s1], overview[s0:s1])[0, 1]), r2(pred[s0:s1], overview[s0:s1])
        rounds.append({"round": r + 1, "start": s0, "end": s1, "r": rr, "r2": rq})
        print(f"{r + 1:>6}{s0:>9}-{s1:<8}{rr:>8.3f}{rq:>8.3f}")
    enc = (int(FIRST_SBOX - 4300), rounds[-1]["end"])
    tot_r = float(np.corrcoef(pred[enc[0]:enc[1]], overview[enc[0]:enc[1]])[0, 1])
    tot_r2 = r2(pred[enc[0]:enc[1]], overview[enc[0]:enc[1]])
    print(f"Whole encryption: r = {tot_r:.3f}, R2 = {tot_r2:.3f}; "
          f"rounds 2-10 mean r = {np.mean([x['r'] for x in rounds[1:]]):.3f}, "
          f"mean R2 = {np.mean([x['r2'] for x in rounds[1:]]):.3f}")

    os.makedirs(OUT_DIR, exist_ok=True)
    np.save(os.path.join(OUT_DIR, "full_trace_prediction.npy"), pred.astype(np.float32))
    with open(os.path.join(OUT_DIR, "full_trace_model.json"), "w") as f:
        json.dump({"spc": spc, "offset_shift": shift, "scheme": scheme, "lags": [int(lags[0]), int(lags[-1])],
                   "alpha": alpha, "groups": groups, "heldout_r2_round1": held,
                   "selection": [{"r2": c[0], "scheme": c[1], "lag_hi": c[2], "alpha": c[3]} for c in configs],
                   "rounds": rounds, "whole_encryption": {"r": tot_r, "r2": tot_r2, "range": enc}}, f, indent=2)

    fig, ax = plt.subplots(4, 1, figsize=(16, 12))
    ax[0].plot(overview, lw=0.2, label="measured"); ax[0].plot(pred, lw=0.2, alpha=0.7, label="predicted")
    ax[0].set_title("Whole encryption (overview trace)"); ax[0].legend(loc="upper right")
    for a, (s0, t) in zip(ax[1:], [(12000, "round 1 SubBytes (fitted round)"),
                                   (12000 + 5 * ROUND_PERIOD, "round 6 SubBytes (unseen)"),
                                   (18800 + 8 * ROUND_PERIOD, "round 9 MixColumns (unseen)")]):
        a.plot(np.arange(s0, s0 + 1200), overview[s0:s0 + 1200], lw=0.7, label="measured")
        a.plot(np.arange(s0, s0 + 1200), pred[s0:s0 + 1200], lw=0.7, label="predicted")
        a.set_title(t); a.legend(loc="upper right", fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "full_trace_model.png"), dpi=90)
    print(f"Saved {OUT_DIR}/full_trace_model.json, .png, full_trace_prediction.npy")


if __name__ == "__main__":
    main()
