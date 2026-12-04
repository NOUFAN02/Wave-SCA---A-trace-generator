"""
LEGACY (superseded 2026-11-22): validates the -O2-era device profile on the SubBytes window only.

Validate the firmware -> synthetic trace tool against the measured traces.

Uses the tool's own path (FirmwareRunner + DeviceProfile + FirmwareTraceGenerator) on the
tiny-AES-c -O2 image for HELD-OUT plaintexts (traces 6000+; the profile was trained on
traces 0-5999), aligns the synthetic full traces with the measured 15,000-sample window and
reports, inside the verified window (round-1 SubBytes) and outside it:
  - per-trace correlation synthetic vs measured (same plaintext)
  - mean-waveform R^2
  - data-leakage correlation rho(t) between synthetic and measured trace-to-trace variation
  - CPA key recovery on the synthetic traces

Run from the project root:  python scripts/validate_synthesis_tool.py [--n 300]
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

from framework.cpa.cpa_engine import CPAEngine
from framework.firmware.firmware_aes_pipeline import FirmwareAESPipeline, FIRST_SBOX_SAMPLE
from framework.firmware.firmware_image import load_firmware
from framework.firmware.firmware_runner import FirmwareRunner
from framework.models.leakage_models import SBoxOutputHW
from framework.paths import TRACES_PATH, PLAINTEXTS_PATH, RESULTS_DIR, firmware_elf_path
from framework.waveform.device_profile import DeviceProfile
from framework.waveform.firmware_trace_generator import FirmwareTraceGenerator

KEY = bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF")
VERIFIED = (2150, 6300)
PROFILE = os.path.join("profiles", "cortex_m0_setup.npz")


class ArrayCPA(CPAEngine):
    def __init__(self, arr):
        self._traces_mmap = arr
        self.traces_path = "in-memory"


def r2(p, y):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def column_corr(P, R):
    Pc, Rc = P - P.mean(0), R - R.mean(0)
    return (Pc * Rc).sum(0) / np.sqrt((Pc ** 2).sum(0) * (Rc ** 2).sum(0) + 1e-30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="held-out traces to synthesise")
    args = ap.parse_args()
    t_start = time.time()
    rng = np.random.default_rng(3)

    with open(PLAINTEXTS_PATH) as f:
        pts = [bytes.fromhex(l.strip()) for l in f if l.strip()]
    measured = np.load(TRACES_PATH, mmap_mode="r")
    T = measured.shape[1]
    idx = np.arange(6000, 6000 + args.n)

    # --- the tool's path ---------------------------------------------------------------
    profile = DeviceProfile.load(PROFILE)
    runner = FirmwareRunner(load_firmware(firmware_elf_path("O2")))
    runner.write("g_key", KEY)
    runner.call("sca_set_key", record=False)
    runner.snapshot()

    def run(pt):
        runner.restore(); runner.write("g_buf", pt)
        return runner.call("sca_encrypt")

    logs = [run(pts[i]) for i in idx]
    ref = [run(rng.bytes(16)) for _ in range(32)]

    # Align: the tool puts cycle c at pre + c*spc; the measured trace has the first round-1
    # S-box lookup (cycle c0) at FIRST_SBOX_SAMPLE. Choose pre so the shift is an integer.
    c0 = FirmwareAESPipeline(np.frombuffer(KEY, np.uint8)).round1_sbox_lookups(logs[0])[0]["start_cycle"]
    spc = profile.samples_per_cycle
    pre = 50 + ((FIRST_SBOX_SAMPLE - c0 * spc) % 1)
    shift = int(round(pre + c0 * spc - FIRST_SBOX_SAMPLE))   # tool index = measured index + shift

    gen = FirmwareTraceGenerator(profile)
    clean, noisy = np.empty((args.n, T)), np.empty((args.n, T), np.float32)
    for b in range(0, args.n, 50):
        part = logs[b:b + 50]
        c, info = gen.synthesize(part, ref + logs, pre_trigger=pre, noise=False)
        clean[b:b + len(part)] = c[:, shift:shift + T]
        noisy[b:b + len(part)] = clean[b:b + len(part)] + np.stack([gen.noise(T, rng) for _ in part])
    print(f"Synthesised {args.n} held-out traces: {info['n_samples']:,} samples each "
          f"(measured window = tool samples {shift}..{shift + T})")

    # --- comparison ------------------------------------------------------------------------
    Y = np.asarray(measured[idx], dtype=np.float64)
    mean_meas = np.zeros(T)
    for s in range(6000, 10000, 1000):
        mean_meas += np.asarray(measured[s:s + 1000], dtype=np.float64).sum(0)
    mean_meas /= 4000
    rho = column_corr(clean, Y)

    def region(mask, name):
        return {
            "region": name,
            "per_trace_pearson": float(np.mean([np.corrcoef(clean[i][mask], Y[i][mask])[0, 1] for i in range(args.n)])),
            "mean_waveform_r2": r2(clean.mean(0)[mask], mean_meas[mask]),
            "max_data_rho": float(np.nanmax(rho[mask])),
        }

    inside = np.zeros(T, bool); inside[VERIFIED[0]:VERIFIED[1]] = True
    results = [region(inside, f"verified window {VERIFIED}"), region(~inside, "outside (device build differs)")]

    lo, hi = VERIFIED
    P = np.array([list(pts[i]) for i in idx], dtype=np.uint8)
    cpa, model = ArrayCPA(noisy[:, lo:hi]), SBoxOutputHW()
    rec = [cpa.run_cpa(P, b, model, sample_range=(0, hi - lo)) for b in range(16)]
    key_syn = bytes(r["best_guess"] for r in rec)
    cpa_real = ArrayCPA(np.asarray(Y[:, lo:hi], np.float32))
    rec_real = [cpa_real.run_cpa(P, b, model, sample_range=(0, hi - lo)) for b in range(16)]

    print(f"\n{'Region':<36} {'per-trace r':>11} {'mean-wave R2':>13} {'max data rho':>13}")
    for r in results:
        print(f"{r['region']:<36} {r['per_trace_pearson']:>11.3f} {r['mean_waveform_r2']:>13.3f} {r['max_data_rho']:>13.3f}")
    print(f"\nCPA on {args.n} SYNTHETIC traces -> key {key_syn.hex().upper()}  "
          f"({sum(a == b for a, b in zip(key_syn, KEY))}/16 bytes correct)")
    print(f"   peak |r| synthetic {np.mean([abs(r['best_corr']) for r in rec]):.3f}  vs  real "
          f"{np.mean([abs(r['best_corr']) for r in rec_real]):.3f} (same {args.n} plaintexts)")
    print(f"   peak positions differ by at most "
          f"{max(abs(a['best_sample'] - b['best_sample']) for a, b in zip(rec, rec_real))} samples")

    out = {"n_traces": args.n, "profile": PROFILE, "regions": results,
           "cpa_synthetic_key": key_syn.hex().upper(), "true_key": KEY.hex().upper(),
           "cpa_peak_corr_synthetic": [abs(r["best_corr"]) for r in rec],
           "cpa_peak_corr_real": [abs(r["best_corr"]) for r in rec_real],
           "cpa_peak_sample_synthetic": [int(r["best_sample"]) + lo for r in rec],
           "cpa_peak_sample_real": [int(r["best_sample"]) + lo for r in rec_real]}
    with open(os.path.join(RESULTS_DIR, "synthesis_tool_validation.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved results/synthesis_tool_validation.json  ({time.time() - t_start:.0f}s)")


if __name__ == "__main__":
    main()
