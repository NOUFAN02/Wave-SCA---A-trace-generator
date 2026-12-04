"""
Step 5: ablation of the waveform (shared) model, every row with the same protocol:

  held-out R2 : fit on even 500-sample blocks of the round-1 mean trace, score odd blocks
  rounds 2-10 : refit on the whole round-1 window, score unseen rounds 2-10 of overview_trace

Rows switch on one ingredient at a time (firmware build, kernel grouping, kernel length,
pipeline context, timing corrections). Kernel settings per row are fixed in advance (taken from
the round-1 selection grid of full_trace_model_v2.py), never chosen on rounds 2-10.

Run from the project root:  python -u scripts/ablation/waveform_ablation.py
"""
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
from scripts.timing.full_trace_model_v2 import basis, make_trains, window_design, predict, ridge
from scripts.timing.integer_timing_search import retime_log

KEY = np.frombuffer(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"), dtype=np.uint8)
BUILD = "target_firmware/build"
DEVICE_ELF = f"{BUILD}/tiny_aes_m0_device.elf"
WRONG_ELF = f"{BUILD}/tiny_aes_m0_O2.elf"
OVERVIEW_OFFSET, FIRST_SBOX, ROUND_PERIOD = 10000, 12286, 16608
FIT_WIN = (10150, 24850)


def r2(p, y):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def emulate(elf, P0, retime=None):
    pipe = FirmwareAESPipeline(KEY, elf_path=elf, samples_per_cycle=15.6)
    log = pipe.run_trace_simulation(P0, max_instructions=0)["execution_log"]
    if retime:
        log = retime_log(log, retime)
    sbox = pipe.sbox_addr
    sb = [e["start_cycle"] for e in log for m in e["mem_events"]
          if m["access"] == "READ" and sbox <= m["address"] < sbox + 256]
    sb = np.array(sb, float); g = np.diff(sb); cuts = np.where(g > 5 * np.median(g))[0]
    firsts = np.r_[sb[0], sb[cuts + 1]]
    return log, sbox, float(sb[0]), float(np.median(np.diff(firsts)))


def evaluate(name, elf, fine, ctx, lag_hi, step, alpha, y, overview, P0, retime=None, note=""):
    log, sbox, first_sb, cyc_round = emulate(elf, P0, retime)
    spc = ROUND_PERIOD / cyc_round
    off = FIRST_SBOX - spc * first_sb - 2.0
    c2s = lambda c: off + spc * np.asarray(c, float)
    starts = np.array([e["start_cycle"] for e in log], float)
    n = len(overview)
    lo, hi = FIT_WIN
    lags, B = basis(-10, lag_hi, step)
    trains = make_trains(n, log, starts, c2s, sbox, fine, ctx, (lo, hi))
    X = window_design(trains, lags, B, lo, hi)
    blk = ((np.arange(lo, hi) - lo) // 500) % 2 == 0
    w = ridge(X[blk], y[lo:hi][blk], alpha)
    held = r2(X[~blk] @ w, y[lo:hi][~blk])
    w = ridge(X, y[lo:hi], alpha)
    pred = predict(trains, w, lags, B, n)
    end = int(off + spc * log[-1]["cumulative_cycle"]) + 50
    rr, rq = [], []
    for r in range(1, 10):
        s0 = int(FIRST_SBOX - 4300 + r * ROUND_PERIOD)
        s1 = s0 + ROUND_PERIOD if r < 9 else min(end, n)
        rr.append(float(np.corrcoef(pred[s0:s1], overview[s0:s1])[0, 1])); rq.append(r2(pred[s0:s1], overview[s0:s1]))
    row = {"name": name, "note": note, "elf": os.path.basename(elf), "cycles_per_round": cyc_round, "spc": spc,
           "grouping": "mnemonic" if True else "", "context": ctx, "lag_hi": lag_hi, "step": step, "alpha": alpha,
           "n_params": int(X.shape[1]), "heldout_r2_round1": held,
           "rounds2_10_r": float(np.mean(rr)), "rounds2_10_r2": float(np.mean(rq))}
    print(f"{name:58s} params {X.shape[1]:5d} | round-1 held-out R2 {held:6.3f} | rounds 2-10 r {np.mean(rr):.3f} "
          f"R2 {np.mean(rq):6.3f}", flush=True)
    return row


def main():
    t0 = time.time()
    traces = np.load(TRACES_PATH, mmap_mode="r")
    mean = np.zeros(traces.shape[1])
    for s in range(0, traces.shape[0], 1000):
        mean += np.asarray(traces[s:s + 1000], np.float64).sum(0)
    mean /= traces.shape[0]
    overview = np.load(os.path.join("data", "overview_trace.npy")).astype(float)
    y = np.zeros(len(overview)); y[OVERVIEW_OFFSET:OVERVIEW_OFFSET + len(mean)] = mean
    with open(PLAINTEXTS_PATH) as f:
        P0 = np.array(list(bytes.fromhex(f.readline().strip())), dtype=np.uint8)
    integ = json.load(open(os.path.join(RESULTS_DIR, "timing", "integer_timing.json")))
    stall = {k: v for k, v in integ["best_with_type_offsets"]["deltas"].items() if v}

    rows = []
    # NB: make_trains(fine=...) only separates S-box loads; grouping class vs mnemonic is done via group_of in v2,
    # which is mnemonic-level. The class-level row is emulated by the v1 'class' scheme below.
    rows.append(evaluate("A  wrong build (gcc 12 -O2), final model settings", WRONG_ELF, False, True, 150, 4, 0.1,
                         y, overview, P0, note="timing from its own round period"))
    rows.append(evaluate("B  correct build, mnemonic pulses, short (56), no context", DEVICE_ELF, False, False, 56, 2,
                         0.01, y, overview, P0))
    rows.append(evaluate("C  + long smooth pulses (150)", DEVICE_ELF, False, False, 150, 4, 0.1, y, overview, P0))
    rows.append(evaluate("D  + pipeline context (= final model)", DEVICE_ELF, False, True, 150, 4, 0.1,
                         y, overview, P0))
    rows.append(evaluate("E  final model + CPA-landmark stall corrections", DEVICE_ELF, False, True, 150, 4, 0.1,
                         y, overview, P0, retime=stall, note=f"deltas {stall}"))

    # rows from other experiments with the same protocol
    v1 = json.load(open(os.path.join(RESULTS_DIR, "timing", "waveform_timing_eval.json")))
    cls = v1["models"]["emulator timing, clock from round period"]
    rows.insert(1, {"name": "B0 correct build, instruction-CLASS pulses, short (64 lags)", "note": "evaluate_timing_waveform.py",
                    "heldout_r2_round1": cls["heldout_r2_round1_mean"],
                    "rounds2_10_r": float(np.mean([x["r"] for x in cls["rounds_overview"][1:]])),
                    "rounds2_10_r2": float(np.mean([x["r2"] for x in cls["rounds_overview"][1:]]))})
    base = json.load(open(os.path.join(RESULTS_DIR, "baseline", "cycle_level_baseline.json")))
    rows.append({"name": "R  one value per instruction + one generic pulse (ABBY/ELMO-style)",
                 "note": "cycle_level_baseline.py", "heldout_r2_round1": base["shared"]["round1_heldout_r2"],
                 "rounds2_10_r": base["shared"]["rounds2_10_mean"]["r"], "rounds2_10_r2": base["shared"]["rounds2_10_mean"]["r2"]})

    os.makedirs(os.path.join(RESULTS_DIR, "ablation"), exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "ablation", "waveform_ablation.json"), "w") as f:
        json.dump({"rows": rows, "seconds": time.time() - t0}, f, indent=2)
    print(f"\n{'row':70s}{'held-out R2':>12}{'rounds2-10 r':>14}{'R2':>8}")
    for r in rows:
        print(f"{r['name']:70s}{r['heldout_r2_round1']:>12.3f}{r['rounds2_10_r']:>14.3f}{r['rounds2_10_r2']:>8.3f}")
    print(f"Saved results/ablation/waveform_ablation.json ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
