"""
Step 1 of build identification: clock-independent timing signature.

For each candidate firmware build, emulate one encryption and record the cycle of every
S-box table read (160 = 10 rounds x 16 bytes). From those, compute timing ratios that do
not depend on the (unknown) samples-per-cycle, and compare them with the same ratios
measured on the physical traces:

    round period / S-box stride        (measured: 16608 / 234)
    column gap   / S-box stride        (measured from the 16 round-1 CPA peaks)
    (first S-box - encryption start) / round period
    encryption length / round period

A build that ran on the device must reproduce all ratios; samples/cycle then follows.

Run from the project root:
    python scripts/build_id/timing_signature.py target_firmware/build/*.elf
"""
import json
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import numpy as np

from framework.firmware.firmware_image import load_firmware
from framework.firmware.firmware_runner import FirmwareRunner
from framework.firmware.firmware_aes_pipeline import MEASURED_SBOX_PEAKS

KEY = bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF")
COL_MAJOR = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]
OVERVIEW_OFFSET = 10000          # trace_set_10k window starts here in overview_trace


def measured_signature():
    """Timing landmarks from the physical traces (samples)."""
    o = np.load(os.path.join("data", "overview_trace.npy")).astype(float)
    x = o - o.mean()
    f = np.fft.rfft(x, n=2 * len(x))
    ac = np.fft.irfft(f * np.conj(f))[: len(x)]
    lo, hi = 14000, 19000                                  # around the first round-period peak
    period = lo + int(np.argmax(ac[lo:hi]))
    # Encryption start/end from the activity envelope (quiet level ~0.002, active ~0.006).
    env = np.convolve(np.abs(o - np.median(o)), np.ones(200) / 200, "same")
    thr = 0.5 * (np.median(env[1000:7000]) + np.median(env[20000:160000]))
    active = np.where(env > thr)[0]
    active = active[(active > 1000) & (active < len(o) - 1000)]
    start, end = int(active[0]), int(active[-1])
    peaks = [MEASURED_SBOX_PEAKS[b] for b in COL_MAJOR]    # in execution order
    d = np.diff(peaks)
    intra = float(np.median([d[i] for i in range(15) if (i + 1) % 4 != 0]))
    inter = float(np.median([d[i] for i in range(15) if (i + 1) % 4 == 0]))
    first = peaks[0] + OVERVIEW_OFFSET
    return {
        "round_period": period, "sbox_intra": intra, "sbox_inter": inter,
        "enc_start": start, "enc_end": end, "first_sbox": first,
        "ratio_round_intra": period / intra,
        "ratio_inter_intra": inter / intra,
        "ratio_lead_round": (first - start) / period,
        "ratio_len_round": (end - start) / period,
    }


def emulated_signature(elf):
    img = load_firmware(elf)
    run = FirmwareRunner(img)
    run.write("g_key", KEY)
    run.call("sca_set_key", record=False)
    run.write("g_buf", bytes(range(16)))
    log = run.call("sca_encrypt")
    sbox = img.symbols["sbox"].address
    reads = [e["start_cycle"] for e in log for me in e["mem_events"]
             if me["access"] == "READ" and sbox <= me["address"] < sbox + 256]
    total = log[-1]["cumulative_cycle"]
    name = os.path.basename(elf)
    if len(reads) < 150:
        return {"elf": name, "error": f"only {len(reads)} S-box reads", "total_cycles": total}
    # Split into rounds at the large gaps (the emulator occasionally logs a read fewer,
    # so do not assume exactly 16 per round).
    reads = np.array(reads)
    d_all = np.diff(reads)
    cut = np.where(d_all > 5 * np.median(d_all))[0]
    rounds = np.split(reads, cut + 1)
    if len(rounds) != 10:
        return {"elf": name, "error": f"{len(rounds)} S-box rounds found", "total_cycles": total}
    firsts = np.array([r[0] for r in rounds])
    period = float(np.median(np.diff(firsts)))
    full = next(r for r in rounds if len(r) == 16)          # a round with all 16 reads
    d = np.diff(full)
    intra = float(np.median([d[i] for i in range(15) if (i + 1) % 4 != 0]))
    inter = float(np.median([d[i] for i in range(15) if (i + 1) % 4 == 0]))
    return {
        "elf": name, "instructions": len(log), "total_cycles": total,
        "sbox_reads": int(len(reads)),
        "round_period": period, "sbox_intra": intra, "sbox_inter": inter,
        "first_sbox": int(firsts[0]),
        "round_periods_all": np.diff(firsts).tolist(),
        "ratio_round_intra": period / intra,
        "ratio_inter_intra": inter / intra,
        "ratio_lead_round": firsts[0] / period,
        "ratio_len_round": total / period,
    }


def main():
    import glob
    raw = sys.argv[1:]
    elfs = []
    for a in raw:
        if any(c in a for c in "*?"):
            elfs.extend(sorted(glob.glob(a)))
        else:
            elfs.append(a)
    m = measured_signature()
    print("MEASURED (samples):")
    for k, v in m.items():
        print(f"  {k:20s} {v:.3f}" if isinstance(v, float) else f"  {k:20s} {v}")
    keys = ["ratio_round_intra", "ratio_inter_intra", "ratio_lead_round", "ratio_len_round"]
    print(f"\n{'build':28s}{'cycles':>7}{'round':>7}{'intra':>6}{'inter':>6}"
          + "".join(f"{k[6:]:>14s}" for k in keys) + f"{'spc':>8}{'score':>8}")
    print(f"{'measured':28s}{'':>7}{'':>7}{'':>6}{'':>6}" + "".join(f"{m[k]:>14.3f}" for k in keys))
    out = {"measured": m, "builds": []}
    for elf in elfs:
        s = emulated_signature(elf)
        out["builds"].append(s)
        if "error" in s:
            print(f"{s['elf']:28s}  {s['error']}")
            continue
        # relative error of each ratio; score = worst one
        rel = [abs(s[k] - m[k]) / m[k] for k in keys]
        s["rel_errors"] = dict(zip(keys, rel))
        s["score"] = max(rel)
        s["spc_from_period"] = m["round_period"] / s["round_period"]
        print(f"{s['elf']:28s}{s['total_cycles']:>7}{s['round_period']:>7.0f}{s['sbox_intra']:>6.0f}"
              f"{s['sbox_inter']:>6.0f}" + "".join(f"{s[k]:>14.3f}" for k in keys)
              + f"{s['spc_from_period']:>8.3f}{s['score']:>8.3f}")
    os.makedirs(os.path.join("results", "build_id"), exist_ok=True)
    with open(os.path.join("results", "build_id", "timing_signature.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
