"""
LEGACY (superseded 2026-11-22): assumes the gcc 12.2 -O2 rebuild at 21.25 samples/cycle. The device build is tiny-AES gcc 7.2.1 -Os at 15.6237 samples/cycle (see docs/PROJECT_STATUS.md).

Validate the real-firmware emulation timing against the measured traces.

For each of the 16 round-1 SubBytes S-box lookups executed by the compiled tiny-AES-c
(Cortex-M0, -O2), the emulated cycle is mapped to a sample index
    sample = FIRST_SBOX_SAMPLE + (cycle - cycle_of_byte0) * samples_per_cycle
and compared with the measured CPA peak of that byte (HW(SBox(P ^ K))).

Passes when every byte lands within TOLERANCE samples of its measured peak.

Usage (from the project root):
    python scripts/build_firmware.py          # once, to compile the firmware
    python scripts/validate_firmware_timing.py [--spc 21.2] [--opt O2]
"""
import argparse
import json
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

from framework.firmware.firmware_aes_pipeline import (
    FirmwareAESPipeline, MEASURED_SBOX_PEAKS, SAMPLES_PER_CYCLE, FIRST_SBOX_SAMPLE,
)
from framework.paths import PLAINTEXTS_PATH, RESULTS_DIR

RECOVERED_KEY = np.frombuffer(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"), dtype=np.uint8)
TOLERANCE = 3  # samples (~0.15 clock cycle)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spc", type=float, default=SAMPLES_PER_CYCLE, help="samples per clock cycle")
    ap.add_argument("--opt", default="O2", help="firmware optimisation level (default O2)")
    ap.add_argument("--n-plaintexts", type=int, default=20, help="plaintexts used for the timing-constancy check")
    args = ap.parse_args()

    with open(PLAINTEXTS_PATH) as f:
        plaintexts = [np.frombuffer(bytes.fromhex(l.strip()), dtype=np.uint8) for l in f if l.strip()]

    pipe = FirmwareAESPipeline(RECOVERED_KEY, opt=args.opt, samples_per_cycle=args.spc)
    res = pipe.run_trace_simulation(plaintexts[0])
    lookups = pipe.round1_sbox_lookups(res["execution_log"])

    # 1. Timing must not depend on the data (tiny-AES-c has no data-dependent branches).
    ref = [(l["byte"], l["start_cycle"]) for l in lookups]
    constant = all(
        [(l["byte"], l["start_cycle"]) for l in pipe.round1_sbox_lookups(pipe.run_trace_simulation(pt)["execution_log"])] == ref
        for pt in plaintexts[1:args.n_plaintexts]
    )

    # 2. Compare simulated vs measured S-box peaks.
    c0 = lookups[0]["start_cycle"]
    rows = []
    for l in lookups:
        b = l["byte"]
        sim = FIRST_SBOX_SAMPLE + (l["start_cycle"] - c0) * args.spc
        rows.append({"byte": b, "cycle": l["start_cycle"] - c0, "measured": MEASURED_SBOX_PEAKS[b],
                     "simulated": round(sim, 1), "error": round(sim - MEASURED_SBOX_PEAKS[b], 1)})

    # 3. Samples/cycle implied by the data (least squares through the byte-0 anchor).
    dc = np.array([r["cycle"] for r in rows], dtype=float)
    ds = np.array([r["measured"] - FIRST_SBOX_SAMPLE for r in rows], dtype=float)
    spc_fit = float(dc @ ds / (dc @ dc))
    fit_err = ds - dc * spc_fit

    max_err = max(abs(r["error"]) for r in rows)
    passed = constant and max_err <= TOLERANCE

    print("=" * 66)
    print(f"Firmware timing validation  ({res['firmware']}, {args.spc} samples/cycle)")
    print("=" * 66)
    print(f"Encryption: {res['total_instructions']} instructions, {res['total_cycles']} cycles")
    print(f"Timing identical for {args.n_plaintexts} plaintexts: {constant}")
    print(f"\n{'Byte':>4} {'Cycle':>6} {'Measured':>9} {'Simulated':>10} {'Error':>7}")
    for r in sorted(rows, key=lambda r: r["cycle"]):
        print(f"{r['byte']:>4} {r['cycle']:>6} {r['measured']:>9} {r['simulated']:>10.1f} {r['error']:>+7.1f}")
    print(f"\nMax |error|: {max_err:.1f} samples (tolerance {TOLERANCE})")
    print(f"Best-fit samples/cycle from the 16 peaks: {spc_fit:.3f} "
          f"(max |error| at that value: {np.max(np.abs(fit_err)):.1f} samples)")
    print("RESULT:", "PASS - simulated S-box timing matches the measured peaks" if passed else "FAIL")

    out = {
        "firmware": res["firmware"], "samples_per_cycle": args.spc,
        "first_sbox_sample": FIRST_SBOX_SAMPLE, "total_cycles": res["total_cycles"],
        "total_instructions": res["total_instructions"], "timing_data_independent": constant,
        "bytes": rows, "max_abs_error": max_err, "tolerance": TOLERANCE,
        "best_fit_samples_per_cycle": spc_fit, "passed": passed,
    }
    path = os.path.join(RESULTS_DIR, "firmware_timing_validation.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {os.path.relpath(path, PROJECT_ROOT)}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
