"""
Judge timing models by the WAVEFORM they produce, then test them on unseen AES rounds.

For a timing model (cycle -> sample map), a linear pulse model is fitted to the measured
MEAN trace of round 1 (10k-trace dataset, very high SNR):

    mean(t) = c + sum_cycles h_clk(t - s_cyc) + sum_events h_class(e)(t - s_e)

  * fit on alternating 500-sample blocks of the dataset window, score R^2 on the others
    (timing-model selection on round 1 only);
  * then, with kernels fitted on the whole round-1 window, predict overview_trace for the
    whole encryption and score every round. Rounds 2-10 are never used for fitting or for
    choosing the timing model (the round-start anchors of calibrate_timing.py are only used
    by the 'integer' models' clock fit; the 'clock' model uses round 1 only).

Run after calibrate_timing.py and integer_timing_search.py:
    python scripts/timing/evaluate_timing_waveform.py
"""
import json
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from framework.firmware.firmware_aes_pipeline import FirmwareAESPipeline
from framework.paths import TRACES_PATH, PLAINTEXTS_PATH, RESULTS_DIR
from framework.waveform.trace_synthesizer import instruction_class, INSTRUCTION_CLASSES
from scripts.timing.integer_timing_search import retime_log

KEY = np.frombuffer(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"), dtype=np.uint8)
DEVICE_ELF = os.path.join("target_firmware", "build", "tiny_aes_m0_device.elf")
OVERVIEW_OFFSET = 10000
FIRST_SBOX = 12286                         # overview sample of the first S-box lookup
ROUND_PERIOD = 16608
LAGS = np.arange(-8, 56)                    # kernel support (samples relative to event/cycle)
TIMING_DIR = os.path.join(RESULTS_DIR, "timing")
FIT_WIN = (10150, 24850)                    # dataset window in overview coordinates


def stamp(n, pos, vals=None):
    """Fractional impulse train of length n."""
    x = np.zeros(n)
    pos = np.asarray(pos, float)
    vals = np.ones(len(pos)) if vals is None else vals
    fl = np.floor(pos).astype(int); fr = pos - fl
    for p, v in ((fl, vals * (1 - fr)), (fl + 1, vals * fr)):
        ok = (p >= 0) & (p < n)
        np.add.at(x, p[ok], v[ok])
    return x


def design(n, log, cyc_to_sample, n_cycles):
    """Columns: lagged impulse trains for the clock and each instruction class."""
    trains = [stamp(n, cyc_to_sample(np.arange(n_cycles)))]
    pos = cyc_to_sample(np.array([e["start_cycle"] for e in log], float))
    cls = np.array([instruction_class(e) for e in log])
    for c in INSTRUCTION_CLASSES:
        m = cls == c
        if m.any():
            trains.append(stamp(n, pos[m]))
    cols = [np.ones(n)]
    for tr in trains:
        for L in LAGS:
            cols.append(np.roll(tr, L) if L >= 0 else np.roll(tr, L))
    X = np.stack(cols, 1)
    return X


def ridge(X, y, alpha=1e-3):
    XtX = X.T @ X
    return np.linalg.solve(XtX + alpha * np.trace(XtX) / len(XtX) * np.eye(len(XtX)), X.T @ y)


def r2(p, y):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def main():
    # ---- measured data
    traces = np.load(TRACES_PATH, mmap_mode="r")
    mean = np.zeros(traces.shape[1])
    for s in range(0, traces.shape[0], 1000):
        mean += np.asarray(traces[s:s + 1000], np.float64).sum(0)
    mean /= traces.shape[0]
    overview = np.load(os.path.join("data", "overview_trace.npy")).astype(float)
    n = len(overview)
    mean_ov = np.full(n, np.nan)
    mean_ov[OVERVIEW_OFFSET:OVERVIEW_OFFSET + len(mean)] = mean
    lo, hi = FIT_WIN
    print(f"overview vs dataset-mean correlation on the dataset window: "
          f"r = {np.corrcoef(overview[lo:hi], mean_ov[lo:hi])[0, 1]:.4f}")

    # ---- emulation (timing is data-independent; plaintext 0)
    pipe = FirmwareAESPipeline(KEY, elf_path=DEVICE_ELF, samples_per_cycle=15.6)
    with open(PLAINTEXTS_PATH) as f:
        P0 = np.array(list(bytes.fromhex(f.readline().strip())), dtype=np.uint8)
    log0 = pipe.run_trace_simulation(P0, max_instructions=0)["execution_log"]
    sbox = pipe.sbox_addr
    first_sb_idx = next(i for i, e in enumerate(log0) for m in e["mem_events"]
                        if m["access"] == "READ" and sbox <= m["address"] < sbox + 256)

    integ = json.load(open(os.path.join(TIMING_DIR, "integer_timing.json")))
    models = {
        "emulator timing, clock from round period": {"deltas": {}, "spc": None},
        "integer best (no type offsets)": {"deltas": integ["best_without_type_offsets"]["deltas"], "spc": None},
        "integer best (with type offsets)": {"deltas": integ["best_with_type_offsets"]["deltas"], "spc": None},
        "push_pop +2 only": {"deltas": {"push_pop": 2}, "spc": None},
    }

    block = (np.arange(n) // 500) % 2 == 0
    win = np.zeros(n, bool); win[lo:hi] = True
    fit_m, test_m = win & block, win & ~block

    results, preds = {}, {}
    for name, cfg in models.items():
        log = retime_log(log0, {k: v for k, v in cfg["deltas"].items() if v})
        starts = np.array([e["start_cycle"] for e in log], float)
        n_cyc = int(np.ceil(log[-1]["cumulative_cycle"]))
        # Clock: round period from the emulator's corrected round length; anchor = first S-box.
        sb_idx = [i for i, e in enumerate(log0) for m in e["mem_events"]
                  if m["access"] == "READ" and sbox <= m["address"] < sbox + 256]
        sb_c = starts[sb_idx]; g = np.diff(sb_c); cuts = np.where(g > 5 * np.median(g))[0]
        firsts = np.r_[sb_c[0], sb_c[cuts + 1]]
        cyc_per_round = float(np.median(np.diff(firsts)))
        spc = ROUND_PERIOD / cyc_per_round
        off = FIRST_SBOX - spc * starts[first_sb_idx]
        c2s = lambda c, spc=spc, off=off: off + spc * np.asarray(c, float)

        X = design(n, log, c2s, n_cyc)
        y = np.nan_to_num(mean_ov)
        w = ridge(X[fit_m], y[fit_m])
        held = r2(X[test_m] @ w, y[test_m])
        w_all = ridge(X[win], y[win])
        pred = X @ w_all
        # Rounds in the overview trace (single trace: noisier than the dataset mean)
        rounds = []
        for r in range(10):
            s0 = int(FIRST_SBOX - 4300 + r * ROUND_PERIOD)
            s1 = min(s0 + ROUND_PERIOD, int(c2s(n_cyc)) + 50)
            rounds.append({"round": r + 1, "r": float(np.corrcoef(pred[s0:s1], overview[s0:s1])[0, 1]),
                           "r2": r2(pred[s0:s1], overview[s0:s1])})
        results[name] = {"spc": spc, "cycles_per_round": cyc_per_round, "heldout_r2_round1_mean": held,
                         "rounds_overview": rounds}
        preds[name] = pred
        rr = [x["r"] for x in rounds]
        print(f"\n{name}\n  spc {spc:.3f} ({cyc_per_round:.0f} cycles/round) | round-1 mean trace held-out R2 = {held:.3f}")
        print("  overview r per round: " + " ".join(f"{v:.2f}" for v in rr)
              + f" | mean rounds 2-10: {np.mean(rr[1:]):.3f}")

    # Noise ceiling: how well does the dataset mean itself predict the overview (round 1 window)?
    ceil_r = float(np.corrcoef(overview[lo:hi], mean_ov[lo:hi])[0, 1])
    os.makedirs(TIMING_DIR, exist_ok=True)
    with open(os.path.join(TIMING_DIR, "waveform_timing_eval.json"), "w") as f:
        json.dump({"noise_ceiling_r_round1": ceil_r, "models": results}, f, indent=2)

    best = max(results, key=lambda k: results[k]["heldout_r2_round1_mean"])
    fig, ax = plt.subplots(3, 1, figsize=(16, 9))
    for a, (s0, s1, t) in zip(ax, [(12000, 13200, "round 1 (SubBytes)"),
                                   (12000 + 5 * ROUND_PERIOD, 13200 + 5 * ROUND_PERIOD, "round 6 (unseen)"),
                                   (18000 + 8 * ROUND_PERIOD, 19200 + 8 * ROUND_PERIOD, "round 9 MixColumns (unseen)")]):
        a.plot(np.arange(s0, s1), overview[s0:s1], lw=0.7, label="measured (overview)")
        a.plot(np.arange(s0, s1), preds[best][s0:s1], lw=0.7, label=f"predicted ({best})")
        a.set_title(t); a.legend(loc="upper right", fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(TIMING_DIR, "waveform_timing_eval.png"), dpi=90)
    print(f"\nBest on round-1 held-out blocks: {best}")
    print(f"Saved {os.path.join(TIMING_DIR, 'waveform_timing_eval.json')} and .png")


if __name__ == "__main__":
    main()
