"""
LEGACY (superseded 2026-11-22): uses the -O2-era device profile. Current simulator: framework/waveform/full_trace_simulator.py (see docs/PROJECT_STATUS.md).

Firmware -> full synthetic power traces.

Runs a Cortex-M0 firmware function in the cycle-accurate emulator once per input and turns
every executed instruction into voltage using a device profile (the learned trace equation
of the measurement setup, built by scripts/build_device_profile.py).

Example (the tiny-AES-c build in this repo):
    python scripts/synthesize_firmware.py ^
        --firmware target_firmware/build/tiny_aes_m0_O2.elf ^
        --set g_key=CAFEBABEDEADBEAFCAFEBABEDEADBEAF --setup sca_set_key ^
        --entry sca_encrypt --vary g_buf --n-traces 20 --out results/synthetic/tiny_aes

Inputs:
  --set NAME=HEX      fixed bytes written before the setup call (repeatable), e.g. the key
  --setup FUNC        optional function called once before all traces (e.g. key expansion)
  --entry FUNC        function whose execution is synthesised, once per trace
  --vary NAME[:LEN]   buffer that gets a different input per trace (plaintext), written
                      before each --entry call; inputs from --inputs FILE (one hex line per
                      trace) or random
  --arg rN=VALUE      argument registers for --entry (symbol, address or int), repeatable
Functions/buffers are symbol names (ELF) or addresses (0x...; required for .hex/.bin).

Outputs (prefix --out):
  _traces.npy  (N, samples) float32 volts      _inputs.txt  input used for each trace
  _instructions.csv  instruction -> sample map  _info.json   settings, coverage, warnings
  _preview.png  first trace
Assumes the SAME chip / board / probe / clock / scope as the profile; peripherals and
interrupts are not emulated.
"""
import argparse
import csv
import json
import os
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np

from framework.firmware.firmware_image import load_firmware
from framework.firmware.firmware_runner import FirmwareRunner
from framework.waveform.device_profile import DeviceProfile
from framework.waveform.firmware_trace_generator import FirmwareTraceGenerator
from framework.waveform.trace_synthesizer import instruction_class

DEFAULT_PROFILE = os.path.join(PROJECT_ROOT, "profiles", "cortex_m0_setup.npz")


def parse_kv(items, what):
    out = {}
    for item in items or []:
        if "=" not in item:
            sys.exit(f"{what} must look like NAME=VALUE, got '{item}'")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def main():
    ap = argparse.ArgumentParser(description="Generate full synthetic power traces for a Cortex-M0 firmware.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--firmware", required=True, help=".elf, .hex or .bin")
    ap.add_argument("--base", default="0x0", help="load address for .bin files (default 0x0)")
    ap.add_argument("--entry", required=True, help="function to synthesise (symbol or address)")
    ap.add_argument("--setup", help="function called once before the traces (optional)")
    ap.add_argument("--set", action="append", help="NAME=HEX fixed bytes (repeatable)")
    ap.add_argument("--vary", help="NAME[:LEN] buffer receiving a new input per trace")
    ap.add_argument("--inputs", help="file with one hex input per line for --vary")
    ap.add_argument("--arg", action="append", help="rN=VALUE argument for --entry (repeatable)")
    ap.add_argument("--setup-arg", action="append", help="rN=VALUE argument for --setup (repeatable)")
    ap.add_argument("--n-traces", type=int, default=10)
    ap.add_argument("--ref-runs", type=int, default=32, help="random-input runs used for feature averages")
    ap.add_argument("--profile", default=DEFAULT_PROFILE)
    ap.add_argument("--no-noise", action="store_true", help="noise-free traces")
    ap.add_argument("--pre-trigger", type=int, default=50, help="samples before the first instruction")
    ap.add_argument("--ram-base", default="0x20000000")
    ap.add_argument("--ram-size", default="0x10000")
    ap.add_argument("--max-instructions", type=int, default=10_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join("results", "synthetic", "trace"))
    args = ap.parse_args()
    t_start = time.time()
    rng = np.random.default_rng(args.seed)

    # 1. Firmware + profile ----------------------------------------------------------
    image = load_firmware(args.firmware, int(args.base, 0))
    profile = DeviceProfile.load(args.profile)
    runner = FirmwareRunner(image, int(args.ram_base, 0), int(args.ram_size, 0),
                            max_instructions=args.max_instructions)
    print(f"Firmware: {os.path.basename(args.firmware)} ({image.format}, {len(image.segments)} segments, "
          f"{len(image.symbols)} symbols)")
    print(f"Profile:  {os.path.basename(args.profile)} ({profile.samples_per_cycle} samples/cycle, "
          f"noise {profile.noise_std * 1e3:.2f} mV)")

    # 2. Fixed inputs + setup --------------------------------------------------------
    for name, hexval in parse_kv(args.set, "--set").items():
        runner.write(name, bytes.fromhex(hexval.replace(" ", "")))
    if args.setup:
        runner.call(args.setup, parse_kv(args.setup_arg, "--setup-arg"), record=False)
        print(f"Setup:    {args.setup} executed")
    runner.snapshot()

    # 3. Per-trace inputs ------------------------------------------------------------
    vary_name, vary_len = None, 0
    if args.vary:
        vary_name, _, length = args.vary.partition(":")
        vary_len = int(length, 0) if length else image.size_of(vary_name)
        if vary_len <= 0:
            sys.exit(f"Length of '{vary_name}' unknown - use --vary {vary_name}:LEN")
    if args.inputs:
        with open(args.inputs) as f:
            inputs = [bytes.fromhex(l.strip()) for l in f if l.strip()][:args.n_traces]
        if vary_name is None:
            sys.exit("--inputs needs --vary")
    elif vary_name:
        inputs = [rng.bytes(vary_len) for _ in range(args.n_traces)]
    else:
        inputs = [b""] * args.n_traces
    entry_args = parse_kv(args.arg, "--arg")

    def run(inp: bytes):
        runner.restore()
        if vary_name:
            runner.write(vary_name, inp)
        return runner.call(args.entry, entry_args)

    # 4. Emulate ---------------------------------------------------------------------
    t0 = time.time()
    logs = [run(inp) for inp in inputs]
    ref_logs = [run(rng.bytes(vary_len)) for _ in range(args.ref_runs)] if vary_name else []
    print(f"Emulated: {len(logs)} traces + {len(ref_logs)} reference runs, "
          f"{len(logs[0])} instructions / {logs[0][-1]['cumulative_cycle']} cycles each ({time.time() - t0:.1f}s)")

    # 5. Synthesise ------------------------------------------------------------------
    gen = FirmwareTraceGenerator(profile)
    traces, info = gen.synthesize(logs, ref_logs + logs, pre_trigger=args.pre_trigger,
                                  noise=not args.no_noise, rng=rng)
    print(f"Traces:   {traces.shape[0]} x {traces.shape[1]:,} samples ({info['timing_mode']} timing)")

    warnings = []
    if info["fallback_classes"]:
        warnings.append(f"{info['fallback_fraction']:.1%} of instructions are of classes the profile never saw "
                        f"({', '.join(info['fallback_classes'])}); a related pulse shape was used for them")
    if runner.peripheral_accesses:
        lo, hi = min(runner.peripheral_accesses), max(runner.peripheral_accesses)
        warnings.append(f"{len(runner.peripheral_accesses)} accesses outside the firmware image "
                        f"(0x{lo:08X}-0x{hi:08X}): peripherals are not emulated")
    for w in warnings:
        print("WARNING:", w)

    # 6. Write outputs ---------------------------------------------------------------
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.save(args.out + "_traces.npy", traces)
    with open(args.out + "_inputs.txt", "w") as f:
        f.writelines(inp.hex().upper() + "\n" for inp in inputs)
    pos, _ = gen.positions(logs[0], args.pre_trigger)
    with open(args.out + "_instructions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "address", "mnemonic", "operands", "class", "start_cycle", "cycles", "sample"])
        for i, (e, s) in enumerate(zip(logs[0], pos)):
            w.writerow([i, f"0x{e['address']:08X}", e["mnemonic"], e["op_str"], instruction_class(e),
                        e["start_cycle"], e["cycles"], int(s)])
    with open(args.out + "_info.json", "w") as f:
        json.dump({"firmware": os.path.abspath(args.firmware), "entry": args.entry, "setup": args.setup,
                   "fixed_inputs": parse_kv(args.set, "--set"), "varying_input": args.vary,
                   "profile": os.path.abspath(args.profile), "profile_metadata": profile.metadata,
                   "noise": not args.no_noise, "seed": args.seed, **info, "warnings": warnings},
                  f, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(14, 7))
    x = np.arange(traces.shape[1])
    axes[0].plot(x, traces[0] * 1e3, lw=0.4, color="#1f4e79")
    axes[0].set_title(f"Synthetic trace - {os.path.basename(args.firmware)} : {args.entry} "
                      f"({traces.shape[1]:,} samples)")
    z = min(4000, traces.shape[1])
    axes[1].plot(x[:z], traces[0, :z] * 1e3, lw=0.7, color="#1f4e79")
    axes[1].set_title(f"First {z} samples")
    for ax in axes:
        ax.set_ylabel("mV"); ax.grid(alpha=0.3)
    axes[1].set_xlabel("Sample")
    plt.tight_layout()
    plt.savefig(args.out + "_preview.png", dpi=150)
    plt.close()

    print(f"Saved:    {args.out}_traces.npy (+ _inputs.txt, _instructions.csv, _info.json, _preview.png)"
          f"  [{time.time() - t_start:.1f}s]")


if __name__ == "__main__":
    main()
