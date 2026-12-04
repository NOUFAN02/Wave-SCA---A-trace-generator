"""
Key recovery on SYNTHETIC traces vs REAL traces.

1. Fit the trace synthesizer on real training traces (traces 0-5999), exactly as Phase 5.
2. For held-out plaintexts (traces 6000-9999) generate synthetic traces (model + noise)
   with the real firmware emulation.
3. Run the same CPA (HW(SBox(P ^ K))) on the synthetic traces and on the real traces of
   the same plaintexts, inside the verified window, and compare:
     - recovered key, peak correlation and peak position per byte
     - traces needed until the correct key byte is ranked 1 (and stays there)

The synthetic traces are generated with the true key, so recovering it is a REALISM test
(does the simulator leak where and as strongly as the device?), not a new attack.

Run from the project root:  python scripts/synthetic_key_recovery.py
"""
import json
import os
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from framework.cpa.cpa_engine import CPAEngine
from framework.models.leakage_models import SBoxOutputHW
from framework.firmware.firmware_aes_pipeline import FirmwareAESPipeline, MEASURED_SBOX_PEAKS
from framework.waveform.trace_synthesizer import InstructionTraceSynthesizer
from framework.paths import TRACES_PATH, PLAINTEXTS_PATH, RESULTS_DIR

KEY = np.frombuffer(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"), dtype=np.uint8)
WINDOW = (2150, 6300)
N_TRAIN, N_ATTACK = 1000, 2000
TRACE_COUNTS = [10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000]


class ArrayCPA(CPAEngine):
    """CPAEngine over an in-memory trace array."""
    def __init__(self, arr):
        self._traces_mmap = arr
        self.traces_path = "in-memory"


def attack(traces, plaintexts):
    """Per byte: CPA on all traces + rank of the true key byte vs number of traces."""
    cpa, model = ArrayCPA(traces), SBoxOutputHW()
    out = []
    for b in range(16):
        res = cpa.run_cpa(plaintexts, b, model, sample_range=(0, traces.shape[1]))
        ranks = []
        for n in TRACE_COUNTS:
            r = cpa.run_cpa(plaintexts, b, model, trace_indices=np.arange(n), sample_range=(0, traces.shape[1]))
            ranks.append(r["ranking"].index(int(KEY[b])) + 1)
        # traces needed: first count from which the true key stays at rank 1
        needed = next((TRACE_COUNTS[i] for i in range(len(ranks)) if all(x == 1 for x in ranks[i:])), None)
        out.append({"byte": b, "recovered": int(res["best_guess"]), "correct": res["best_guess"] == KEY[b],
                    "peak_corr": abs(float(res["best_corr"])), "peak_sample": int(res["best_sample"]) + WINDOW[0],
                    "ranks": ranks, "traces_needed": needed})
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(7)
    with open(PLAINTEXTS_PATH) as f:
        pts = np.array([list(bytes.fromhex(l.strip())) for l in f if l.strip()], dtype=np.uint8)
    traces = np.load(TRACES_PATH, mmap_mode="r")
    T = traces.shape[1]
    lo, hi = WINDOW

    print("[1] Fitting the synthesizer on real training traces...")
    pipe = FirmwareAESPipeline(KEY)
    n_instr = pipe.instructions_until_sample(pts[0], T + 100)
    train_idx = np.sort(rng.choice(6000, N_TRAIN, replace=False))
    logs_train = [pipe.run_trace_simulation(pts[i], n_instr)["execution_log"] for i in train_idx]
    mean_train = np.zeros(T)
    for s in range(0, 6000, 1000):
        mean_train += np.asarray(traces[s:s + 1000], dtype=np.float64).sum(0)
    mean_train /= 6000
    window = np.zeros(T, bool); window[lo:hi] = True
    synth = InstructionTraceSynthesizer(T, ridge_alpha=1e-2).fit(
        logs_train, np.asarray(traces[train_idx], dtype=np.float64), mean_train,
        mean_fit_mask=window, data_fit_mask=window)

    print(f"[2] Generating {N_ATTACK} synthetic traces for held-out plaintexts...")
    attack_idx = np.arange(6000, 6000 + N_ATTACK)
    synth_traces = np.stack([
        synth.synthesize(pipe.run_trace_simulation(pts[i], n_instr)["execution_log"], noise=True, rng=rng)[lo:hi]
        for i in attack_idx]).astype(np.float32)
    real_traces = np.asarray(traces[attack_idx, lo:hi], dtype=np.float32)
    P = pts[attack_idx]

    print("[3] CPA on synthetic and on real traces (same plaintexts)...")
    res_syn, res_real = attack(synth_traces, P), attack(real_traces, P)

    key_syn = bytes(r["recovered"] for r in res_syn).hex().upper()
    key_real = bytes(r["recovered"] for r in res_real).hex().upper()
    print(f"\n{'Byte':>4} | {'Synthetic: key  |r|  sample  traces':>36} | {'Real: key  |r|  sample  traces':>31}")
    for s, r in zip(res_syn, res_real):
        print(f"{s['byte']:>4} | 0x{s['recovered']:02X}  {s['peak_corr']:.3f}  {s['peak_sample']:>5}  "
              f"{str(s['traces_needed']):>6}       | 0x{r['recovered']:02X}  {r['peak_corr']:.3f}  "
              f"{r['peak_sample']:>5}  {str(r['traces_needed']):>6}")
    print(f"\nSynthetic traces -> key {key_syn}  ({sum(r['correct'] for r in res_syn)}/16 bytes)")
    print(f"Real traces      -> key {key_real}  ({sum(r['correct'] for r in res_real)}/16 bytes)")
    print(f"True key            {bytes(KEY).hex().upper()}")
    corr_syn = [r["peak_corr"] for r in res_syn]; corr_real = [r["peak_corr"] for r in res_real]
    need_syn = [r["traces_needed"] or np.nan for r in res_syn]; need_real = [r["traces_needed"] or np.nan for r in res_real]
    print(f"Mean peak |r|: synthetic {np.mean(corr_syn):.3f} vs real {np.mean(corr_real):.3f}")
    print(f"Median traces to stable rank 1: synthetic {np.nanmedian(need_syn):.0f} vs real {np.nanmedian(need_real):.0f}")
    print(f"Peak-position difference (synthetic - real): max {max(abs(s['peak_sample'] - r['peak_sample']) for s, r in zip(res_syn, res_real))} samples")

    # Figure: rank of the true key vs number of traces
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, res, title in ((axes[0], res_real, "Real traces"), (axes[1], res_syn, "Synthetic traces")):
        for r in res:
            ax.plot(TRACE_COUNTS, r["ranks"], marker=".", lw=0.8, alpha=0.8)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(f"{title}: rank of true key byte (16 bytes)")
        ax.set_xlabel("Number of traces"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("Rank (1 = recovered)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "synthetic_vs_real_key_recovery.png"), dpi=170)
    plt.close()

    with open(os.path.join(RESULTS_DIR, "synthetic_key_recovery.json"), "w") as f:
        json.dump({"window": list(WINDOW), "n_train": N_TRAIN, "n_attack": N_ATTACK, "trace_counts": TRACE_COUNTS,
                   "true_key": bytes(KEY).hex().upper(), "synthetic": res_syn, "real": res_real,
                   "key_synthetic": key_syn, "key_real": key_real}, f, indent=2, default=lambda o: bool(o) if isinstance(o, np.bool_) else str(o))
    print(f"\nSaved results/synthetic_key_recovery.json and results/synthetic_vs_real_key_recovery.png ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
