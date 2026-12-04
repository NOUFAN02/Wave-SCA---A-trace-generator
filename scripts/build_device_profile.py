"""
LEGACY (superseded 2026-11-22): builds profiles/cortex_m0_setup.npz from the -O2 rebuild, round-1 SubBytes window only. Current simulator: scripts/simulator/build_full_simulator.py.

Build a device profile (the learned trace equation) from measured traces.

The profile describes the hardware / measurement setup (chip, board, probe, clock, scope)
and is reused by scripts/synthesize_firmware.py for ANY firmware on that setup.

It is fitted on the region where the emulated firmware is verified to match the device
(round-1 SubBytes of tiny-AES-c -O2, samples 2150-6300), using training traces only.

Run from the project root:
    python scripts/build_device_profile.py [--out profiles/cortex_m0_setup.npz]
"""
import argparse
import datetime
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import numpy as np

from framework.firmware.firmware_aes_pipeline import FirmwareAESPipeline, SAMPLES_PER_CYCLE, FIRST_SBOX_SAMPLE
from framework.paths import TRACES_PATH, PLAINTEXTS_PATH
from framework.waveform.device_profile import DeviceProfile
from framework.waveform.trace_synthesizer import InstructionTraceSynthesizer, INSTRUCTION_CLASSES, instruction_class

KEY = np.frombuffer(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"), dtype=np.uint8)
WINDOW = (2150, 6300)
TRAIN_POOL = 6000          # traces 0..5999 are training data; 6000.. stay held out for validation
N_TRAIN = 1000
RIDGE_ALPHA = 1e-2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("profiles", "cortex_m0_setup.npz"))
    args = ap.parse_args()

    with open(PLAINTEXTS_PATH) as f:
        pts = np.array([list(bytes.fromhex(l.strip())) for l in f if l.strip()], dtype=np.uint8)
    traces = np.load(TRACES_PATH, mmap_mode="r")
    T = traces.shape[1]
    lo, hi = WINDOW

    print(f"Emulating {N_TRAIN} training plaintexts on tiny-AES-c -O2...")
    pipe = FirmwareAESPipeline(KEY)
    n_instr = pipe.instructions_until_sample(pts[0], T + 100)
    idx = np.sort(np.random.default_rng(11).choice(TRAIN_POOL, N_TRAIN, replace=False))
    logs = [pipe.run_trace_simulation(pts[i], n_instr)["execution_log"] for i in idx]

    print("Fitting the trace equation on the verified window...")
    mean = np.zeros(T)
    for s in range(0, TRAIN_POOL, 1000):
        mean += np.asarray(traces[s:s + 1000], dtype=np.float64).sum(0)
    mean /= TRAIN_POOL
    window = np.zeros(T, bool); window[lo:hi] = True
    synth = InstructionTraceSynthesizer(T, ridge_alpha=RIDGE_ALPHA).fit(
        logs, np.asarray(traces[idx], dtype=np.float64), mean, mean_fit_mask=window, data_fit_mask=window)

    in_window = [e for e in logs[0] if lo - synth.lags[-1] <= e["sample"] < hi - synth.lags[0]]
    classes = [instruction_class(e) for e in in_window]
    counts = {c: classes.count(c) for c in INSTRUCTION_CLASSES}
    noise = float(np.median(synth.noise_std[lo:hi]))

    # Noise colour: power spectrum of the residuals (measured - mean - predicted data part)
    # of training traces inside the window -> FIR kernel used to colour white noise.
    resid = np.stack([np.asarray(traces[idx[i]], dtype=np.float64)[lo:hi] - mean[lo:hi]
                      - synth.predict_data(logs[i])[lo:hi] for i in range(300)])
    noise_kernel = DeviceProfile.noise_kernel_from_residuals(resid)

    profile = DeviceProfile.from_synthesizer(synth, SAMPLES_PER_CYCLE, noise, counts, metadata={
        "created": datetime.date.today().isoformat(),
        "setup": "Cortex-M0 target of trace_set_10k.npy (same board / probe / scope settings)",
        "training_firmware": "tiny-AES-c, arm-none-eabi-gcc 12.2 -O2 (target_firmware/build/tiny_aes_m0_O2.elf)",
        "training_window_samples": list(WINDOW),
        "training_traces": f"{N_TRAIN} of traces 0-{TRAIN_POOL - 1}",
        "ridge_alpha": RIDGE_ALPHA,
        "timing_anchor": f"first round-1 S-box lookup at sample {FIRST_SBOX_SAMPLE}",
        "noise_model": "Gaussian, coloured with an FIR kernel matching the residual power spectrum",
    })
    profile.noise_kernel = noise_kernel
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    profile.save(args.out)

    print(f"\nSaved {args.out}")
    print(f"  samples/cycle {profile.samples_per_cycle}, noise {noise * 1e3:.2f} mV, "
          f"pulse length {len(profile.lags)} samples ({profile.lags[0]}..{profile.lags[-1]})")
    print("  training events per instruction class:", counts)
    if profile.unseen_classes(1):
        print("  NOTE: no training events for", profile.unseen_classes(1),
              "- the generator borrows a related pulse for these and reports it")


if __name__ == "__main__":
    main()
