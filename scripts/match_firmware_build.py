"""
Score how well a compiled firmware build matches the measured device, across the whole
round-1 timeline, using CPA landmarks on three known intermediates:

    AddRoundKey (round 0):  P ^ K            (before SubBytes)
    SubBytes    (round 1):  SBox(P ^ K)      (the S-box region)
    MixColumns  (round 1):  MixColumns out   (after SubBytes)

For each, the measured leak sample is found by CPA on the real traces, and the emulated
store of that value is located in the firmware's execution. A single clock-to-sample fit
(offset + samples/cycle) is made over all landmarks; the residual error tells whether the
build runs the same instructions at the same times as the device.

Run from the project root:
    python scripts/match_firmware_build.py --elf <firmware.elf> [--buf g_ct] [--n 3000]
"""
import argparse
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import numpy as np

from framework.firmware.firmware_image import load_firmware
from framework.firmware.firmware_runner import FirmwareRunner
from framework.firmware.firmware_aes_pipeline import MEASURED_SBOX_PEAKS
from framework.models.aes import SBOX, HW_LUT
from framework.paths import TRACES_PATH, PLAINTEXTS_PATH

KEY = np.frombuffer(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"), dtype=np.uint8)
COL_MAJOR = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]


def xtime(x):
    return ((x << 1) ^ (((x >> 7) & 1) * 0x1B)) & 0xFF


def intermediates(P):
    """Round-0 AddRoundKey, round-1 SubBytes and round-1 MixColumns outputs, per state byte."""
    ark = P ^ KEY
    sb = SBOX[ark]
    sr = sb.copy()                                   # ShiftRows on state[col][row] (byte = 4*col+row)
    for r in range(1, 4):
        for c in range(4):
            sr[:, 4 * c + r] = sb[:, 4 * ((c + r) % 4) + r]
    mc = np.zeros_like(sr)
    for c in range(4):
        a = [sr[:, 4 * c + r].astype(np.int64) for r in range(4)]
        t = a[0] ^ a[1] ^ a[2] ^ a[3]
        for r in range(4):
            mc[:, 4 * c + r] = a[r] ^ t ^ xtime(a[r] ^ a[(r + 1) % 4])
    return ark, sb, mc


def measured_peaks(values, traces, window, n):
    """CPA peak sample of HW(values[:,b]) in `window`, per state byte."""
    lo, hi = window
    Y = np.asarray(traces[:n, lo:hi], dtype=np.float64)
    Yc = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)
    peaks = []
    for b in range(16):
        x = HW_LUT[values[:n, b]].astype(np.float64)
        x = (x - x.mean()) / (x.std() + 1e-12)
        r = np.abs(x @ Yc / n)
        peaks.append(lo + int(np.argmax(r)))
    return peaks


def emulated_landmarks(elf, buf_name, ark0, sb0, mc0):
    """Start cycle of the store of each AddRoundKey / S-box / MixColumns byte, for one plaintext."""
    img = load_firmware(elf)
    run = FirmwareRunner(img)
    run.write("g_key", bytes(KEY)); run.call("sca_set_key", record=False); run.snapshot()
    P0 = np.arange(16, dtype=np.uint8) * 7 + 3            # arbitrary fixed plaintext
    run.restore(); run.write("g_buf", bytes(P0))
    log = run.call("sca_encrypt")
    buf = img.resolve(buf_name)
    sbox = img.symbols["sbox"].address

    ark = {b: None for b in range(16)}
    mc = {b: None for b in range(16)}
    sbox_cyc, last_state_byte = {}, None
    ark0b, sb0b, mc0b = ark0[0], sb0[0], mc0[0]           # values for P0 (first row)
    i0 = intermediates(P0[None, :])
    ark0b, sb0b, mc0b = i0[0][0], i0[1][0], i0[2][0]
    last_sbox_cycle = -1
    for e in log:
        for me in e["mem_events"]:
            a, v = me["address"], me["value"] & 0xFF
            if me["access"] == "READ" and buf <= a < buf + 16:
                last_state_byte = a - buf
            elif me["access"] == "READ" and sbox <= a < sbox + 256 and last_state_byte is not None:
                if last_state_byte not in sbox_cyc:
                    sbox_cyc[last_state_byte] = e["start_cycle"]
                    last_sbox_cycle = e["start_cycle"]
            elif me["access"] == "WRITE" and buf <= a < buf + 16:
                b = a - buf
                if ark[b] is None and v == ark0b[b]:
                    ark[b] = e["start_cycle"]
                if v == mc0b[b] and e["start_cycle"] > last_sbox_cycle and mc[b] is None and last_sbox_cycle > 0:
                    mc[b] = e["start_cycle"]
    return ark, sbox_cyc, mc, len(log), log[-1]["cumulative_cycle"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--elf", required=True)
    ap.add_argument("--buf", default="g_ct", help="state buffer symbol the cipher writes to")
    ap.add_argument("--n", type=int, default=3000, help="real traces for the CPA landmark search")
    args = ap.parse_args()

    with open(PLAINTEXTS_PATH) as f:
        P = np.array([list(bytes.fromhex(l.strip())) for l in f if l.strip()], dtype=np.uint8)
    traces = np.load(TRACES_PATH, mmap_mode="r")
    T = traces.shape[1]
    ark_v, sb_v, mc_v = intermediates(P)

    print("Finding measured leak samples (CPA on real traces)...")
    ark_meas = measured_peaks(ark_v, traces, (0, 2200), args.n)
    mc_meas = measured_peaks(mc_v, traces, (6300, T), args.n)
    sb_meas = MEASURED_SBOX_PEAKS

    print(f"Emulating {os.path.basename(args.elf)} ...")
    ark_cyc, sb_cyc, mc_cyc, n_instr, n_cyc = emulated_landmarks(args.elf, args.buf, ark_v, sb_v, mc_v)
    print(f"  {n_instr} instructions, {n_cyc} cycles")

    # Collect (cycle, measured_sample) landmarks. AddRoundKey bytes 0-6 leak before/at the
    # window edge and are unreliable, so use bytes 7-15 for ARK.
    rows = []
    for b in range(7, 16):
        if ark_cyc[b] is not None:
            rows.append(("ARK", b, ark_cyc[b], ark_meas[b]))
    for b in range(16):
        if b in sb_cyc:
            rows.append(("SB", b, sb_cyc[b], sb_meas[b]))
    for b in range(16):
        if mc_cyc[b] is not None:
            rows.append(("MC", b, mc_cyc[b], mc_meas[b]))
    cyc = np.array([r[2] for r in rows], float)
    smp = np.array([r[3] for r in rows], float)
    A = np.stack([np.ones(len(cyc)), cyc], 1)
    (off, spc), *_ = np.linalg.lstsq(A, smp, rcond=None)
    err = A @ [off, spc] - smp

    def grp(tag):
        e = [abs(err[i]) for i, r in enumerate(rows) if r[0] == tag]
        return (np.mean(e), np.max(e), len(e)) if e else (float("nan"),) * 3

    print(f"\nFit: samples/cycle = {spc:.3f}, offset = {off:.1f}")
    print(f"{'region':<6}{'byte':>5}{'cycle':>7}{'measured':>10}{'fit':>8}{'err':>7}")
    for (tag, b, c, m), e in zip(rows, err):
        print(f"{tag:<6}{b:>5}{c:>7}{m:>10}{off + c * spc:>8.0f}{e:>+7.1f}")
    print(f"\nRMS error {np.sqrt(np.mean(err ** 2)):.1f} samples | "
          f"max {np.max(np.abs(err)):.1f} | ARK {grp('ARK')[0]:.0f}/{grp('ARK')[1]:.0f}  "
          f"SB {grp('SB')[0]:.0f}/{grp('SB')[1]:.0f}  MC {grp('MC')[0]:.0f}/{grp('MC')[1]:.0f}  (mean/max per region)")
    ok = np.max(np.abs(err)) <= 5
    print("VERDICT:", "FULL-TIMELINE MATCH (all landmarks within 5 samples)" if ok
          else "partial - this build does not fully match the device")


if __name__ == "__main__":
    main()
