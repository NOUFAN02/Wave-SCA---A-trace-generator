"""
Key-recovery test on SYNTHETIC traces.

1. Fit the trace synthesizer on real training traces (device key CAFEBABE...).
2. Generate synthetic traces for a NEW key chosen by us (the pulse shapes are key-independent).
3. Run CPA (HW of the S-box output) on the synthetic traces and check that the new key is recovered.
4. Compare how many traces are needed with the same attack on the real traces.

Only the verified window (round-1 SubBytes, samples 2150-6300) is used.

Usage (from the project root):
    python scripts/recover_key_from_synthetic.py [--key 00112233445566778899AABBCCDDEEFF] [--n 2000]
"""
import argparse
import json
import os
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import numpy as np

from framework.firmware.firmware_aes_pipeline import FirmwareAESPipeline
from framework.waveform.trace_synthesizer import InstructionTraceSynthesizer
from framework.models.aes import SBOX, HW_LUT
from framework.paths import TRACES_PATH, PLAINTEXTS_PATH, RESULTS_DIR

DEVICE_KEY = np.frombuffer(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"), dtype=np.uint8)
WINDOW = (2150, 6300)
N_FIT = 1000
STEPS = [25, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000]


def cpa_ranks(plaintexts, traces, key, n_values):
    """Rank of the true key byte (1 = recovered) for each byte and each number of traces."""
    lo, hi = WINDOW
    T = np.asarray(traces[:, lo:hi], dtype=np.float64)
    out = {}
    guesses = np.arange(256, dtype=np.uint8)
    for n in n_values:
        Tn = T[:n] - T[:n].mean(0)
        Tn /= np.sqrt((Tn ** 2).sum(0)) + 1e-30
        ranks, best = [], []
        for b in range(16):
            H = HW_LUT[SBOX[plaintexts[:n, b, None] ^ guesses[None, :]]].astype(np.float64)
            H -= H.mean(0)
            H /= np.sqrt((H ** 2).sum(0)) + 1e-30
            score = np.max(np.abs(H.T @ Tn), axis=1)          # 256 guesses
            order = np.argsort(score)[::-1]
            ranks.append(int(np.where(order == key[b])[0][0]) + 1)
            best.append(int(order[0]))
        out[n] = {"ranks": ranks, "recovered_key": bytes(best).hex().upper(),
                  "bytes_recovered": int(sum(r == 1 for r in ranks))}
    return out


def traces_needed(results):
    """Smallest n from which all 16 bytes stay at rank 1."""
    ns = sorted(results)
    for i, n in enumerate(ns):
        if all(results[m]["bytes_recovered"] == 16 for m in ns[i:]):
            return n
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default="00112233445566778899AABBCCDDEEFF", help="new AES-128 key (hex)")
    ap.add_argument("--n", type=int, default=2000, help="synthetic traces to generate")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    new_key = np.frombuffer(bytes.fromhex(args.key), dtype=np.uint8)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    with open(PLAINTEXTS_PATH) as f:
        plaintexts = np.array([list(bytes.fromhex(l.strip())) for l in f if l.strip()], dtype=np.uint8)
    traces = np.load(TRACES_PATH, mmap_mode="r")
    T = traces.shape[1]

    # 1. Fit the synthesizer on real traces (device key), traces 0..5999 only.
    print(f"[1] Fitting synthesizer on {N_FIT} real traces (device key)...")
    dev = FirmwareAESPipeline(DEVICE_KEY)
    n_instr = dev.instructions_until_sample(plaintexts[0], T + 100)
    fit_idx = np.sort(rng.choice(6000, N_FIT, replace=False))
    logs_fit = [dev.run_trace_simulation(plaintexts[i], n_instr)["execution_log"] for i in fit_idx]
    mean_fit = np.zeros(T)
    for s in range(0, 6000, 1000):
        mean_fit += np.asarray(traces[s:s + 1000], dtype=np.float64).sum(0)
    mean_fit /= 6000
    window = np.zeros(T, bool); window[WINDOW[0]:WINDOW[1]] = True
    synth = InstructionTraceSynthesizer(T, ridge_alpha=1e-2).fit(
        logs_fit, np.asarray(traces[fit_idx], dtype=np.float64), mean_fit,
        mean_fit_mask=window, data_fit_mask=window)

    # 2. Synthetic traces for the NEW key, random plaintexts.
    print(f"[2] Generating {args.n} synthetic traces for new key {args.key.upper()}...")
    new = FirmwareAESPipeline(new_key)
    pts_syn = rng.integers(0, 256, size=(args.n, 16), dtype=np.uint8)
    syn = np.stack([synth.synthesize(new.run_trace_simulation(p, n_instr)["execution_log"], noise=True, rng=rng)
                    for p in pts_syn])

    # 3. CPA on synthetic traces (new key) and, for comparison, on real held-out traces (device key).
    steps = [s for s in STEPS if s <= args.n]
    print("[3] CPA attacks...")
    res_syn = cpa_ranks(pts_syn, syn, new_key, steps)
    real_idx = np.arange(6000, 6000 + max(steps))       # held-out real traces
    res_real = cpa_ranks(plaintexts[real_idx], np.asarray(traces[real_idx]), DEVICE_KEY, steps)

    print(f"\n{'Traces':>7} | {'Synthetic (new key)':>20} | {'Real (device key)':>18}")
    print("-" * 52)
    for n in steps:
        print(f"{n:>7} | {res_syn[n]['bytes_recovered']:>11}/16 bytes | {res_real[n]['bytes_recovered']:>10}/16 bytes")
    final = res_syn[steps[-1]]["recovered_key"]
    print(f"\nNew key            : {args.key.upper()}")
    print(f"Recovered (synth.) : {final}  ->  {'MATCH' if final == args.key.upper() else 'NO MATCH'}")
    print(f"Traces needed for all 16 bytes: synthetic {traces_needed(res_syn)}, real {traces_needed(res_real)}")

    out = {"new_key": args.key.upper(), "recovered_key_synthetic": final,
           "match": final == args.key.upper(), "window": list(WINDOW),
           "traces_needed_synthetic": traces_needed(res_syn), "traces_needed_real": traces_needed(res_real),
           "synthetic": {str(k): v for k, v in res_syn.items()}, "real": {str(k): v for k, v in res_real.items()}}
    path = os.path.join(RESULTS_DIR, "synthetic_key_recovery.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {os.path.relpath(path, PROJECT_ROOT)}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
