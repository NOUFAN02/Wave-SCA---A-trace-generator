"""
Integer stall-cycle search (physically interpretable timing model).

Each instruction group g gets an integer correction d_g in {-1, 0, +1, +2} cycles relative to
the emulator's zero-wait-state Cortex-M0 table. For every combination, only the clock rate
(spc) and an offset are fitted by least squares to the measured anchors (round-1 CPA
landmarks + round starts of rounds 2-10, from calibrate_timing.py). Optionally one constant
leak-latency offset per landmark type (SB, MC relative to ARK) is allowed: a load and a store
can leak at different points of their pulse, but such offsets cannot absorb drift.

Run after calibrate_timing.py:  python scripts/timing/integer_timing_search.py
"""
import itertools
import json
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import numpy as np

from framework.firmware.firmware_aes_pipeline import FirmwareAESPipeline
from framework.paths import PLAINTEXTS_PATH, RESULTS_DIR

KEY = np.frombuffer(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"), dtype=np.uint8)
DEVICE_ELF = os.path.join("target_firmware", "build", "tiny_aes_m0_device.elf")
RAM_BASE = 0x20000000
TIMING_DIR = os.path.join(RESULTS_DIR, "timing")
VALUES = (-1, 0, 1, 2)

CONDITIONAL = {"beq", "bne", "bcs", "bhs", "bcc", "blo", "bmi", "bpl", "bvs", "bvc",
               "bhi", "bls", "bge", "blt", "bgt", "ble"}


def group(e):
    """Timing group of one executed instruction (None = keep emulator timing)."""
    m = e["mnemonic"].split(".")[0]
    if m.startswith("ldr"):
        reads = [x for x in e["mem_events"] if x["access"] == "READ"]
        return "load_flash" if any(x["address"] < RAM_BASE for x in reads) else "load_ram"
    if m.startswith("str"):
        return "store"
    if m in CONDITIONAL:
        return "bcond_taken" if e["cycles"] == 3 else None
    if m in ("b", "bl", "bx", "blx"):
        return "b_bl_bx"
    if m in ("push", "pop"):
        return "push_pop"
    if m in ("muls", "mul"):
        return "muls"
    return None


GROUPS = ["load_flash", "load_ram", "store", "bcond_taken", "b_bl_bx", "push_pop", "muls"]


def counts_before(log):
    M = np.zeros((len(log), len(GROUPS)))
    for i, e in enumerate(log):
        g = group(e)
        if g is not None:
            M[i, GROUPS.index(g)] = 1
    return np.vstack([np.zeros(len(GROUPS)), np.cumsum(M, 0)[:-1]])


def retime_log(log, deltas):
    """Copy of `log` with each instruction's cycles corrected by deltas[group]."""
    out, t = [], 0.0
    for e in log:
        g = group(e)
        c = e["cycles"] + (deltas.get(g, 0) if g else 0)
        e2 = dict(e)
        e2["cycles"] = c
        e2["start_cycle"] = t
        t += c
        e2["cumulative_cycle"] = t
        out.append(e2)
    return out


def main():
    model = json.load(open(os.path.join(TIMING_DIR, "timing_model.json")))
    anchors = model["anchors"]
    pipe = FirmwareAESPipeline(KEY, elf_path=DEVICE_ELF, samples_per_cycle=15.6)
    with open(PLAINTEXTS_PATH) as f:
        P0 = np.array(list(bytes.fromhex(f.readline().strip())), dtype=np.uint8)
    log = pipe.run_trace_simulation(P0, max_instructions=0)["execution_log"]
    start = np.array([e["start_cycle"] for e in log], float)
    N_all = counts_before(log)
    print("Instruction counts per group (whole encryption):",
          {g: int(N_all[-1, i] + (group(log[-1]) == g)) for i, g in enumerate(GROUPS)})

    types = np.array([a["type"] for a in anchors])
    cyc = np.array([a["cycle"] for a in anchors], float)
    y = np.array([a["sample"] for a in anchors], float)
    N = N_all[np.searchsorted(start, cyc)]
    is_sb = (types == "SB").astype(float)
    is_mc = (types == "MC").astype(float)

    rows = []
    for toff in (False, True):
        for combo in itertools.product(VALUES, repeat=len(GROUPS)):
            d = np.array(combo, float)
            t = cyc + N @ d                                   # corrected cycle of each anchor
            cols = [np.ones(len(t)), t] + ([is_sb, is_mc] if toff else [])
            A = np.stack(cols, 1)
            coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            res = A @ coef - y
            rows.append((float(np.sqrt(np.mean(res ** 2))), toff, combo, coef, res))
    rows.sort(key=lambda r: r[0])

    def show(r):
        rmse, toff, combo, coef, res = r
        by = "/".join(f"{np.sqrt(np.mean(res[types == k] ** 2)):.0f}" for k in ("ARK", "SB", "MC", "ROUND"))
        ds = " ".join(f"{g}={v:+d}" for g, v in zip(GROUPS, combo) if v)
        offs = f" SB{coef[2]:+.0f} MC{coef[3]:+.0f}" if toff else ""
        print(f"  RMSE {rmse:5.1f} max {np.max(np.abs(res)):5.1f}  spc {coef[1]:7.3f}  "
              f"[ARK/SB/MC/ROUND {by}]{offs}  {ds or '(emulator timing)'}")

    base = next(r for r in rows if not r[1] and not any(r[2]))
    print("\nBaseline (emulator timing):"); show(base)
    for toff in (False, True):
        print(f"\nBest integer models {'with' if toff else 'without'} per-type leak offsets:")
        for r in [x for x in rows if x[1] == toff][:8]:
            show(r)

    best = next(r for r in rows if r[1])
    best_nt = next(r for r in rows if not r[1])
    out = {
        "groups": GROUPS,
        "baseline_rmse": base[0],
        "best_with_type_offsets": {"rmse": best[0], "deltas": dict(zip(GROUPS, best[2])),
                                   "spc": float(best[3][1]), "offset": float(best[3][0]),
                                   "sb_offset": float(best[3][2]), "mc_offset": float(best[3][3])},
        "best_without_type_offsets": {"rmse": best_nt[0], "deltas": dict(zip(GROUPS, best_nt[2])),
                                      "spc": float(best_nt[3][1]), "offset": float(best_nt[3][0])},
    }
    with open(os.path.join(TIMING_DIR, "integer_timing.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {os.path.join(TIMING_DIR, 'integer_timing.json')}")


if __name__ == "__main__":
    main()
