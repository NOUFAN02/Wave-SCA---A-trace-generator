"""
Timing calibration: replace the free per-stage warp with a PHYSICAL timing model.

The emulator counts ARMv6-M architectural cycles. The real chip adds stall cycles
(e.g. flash wait states, taken-branch refill), so emulated time drifts from measured time
within a round. Model:

    sample(event) = a + spc * ( cycle(event) + sum_k w_k * N_k(event) )

    spc   : ONE physical clock rate (samples per CPU cycle)
    N_k   : number of events of category k executed before `event`
    w_k   : extra stall cycles per event of category k (expected ~integer)

Anchors (cycle -> measured sample, all in overview_trace coordinates):
  * round-1 CPA landmarks: AddRoundKey stores (bytes 7-15), 16 S-box lookups, 16 MixColumns
    stores, from the 10k measured traces (window offset +10000 in the overview trace);
  * round starts: first S-box lookup of rounds 2-10, located in overview_trace by aligning
    each round to round 1 (the code is identical, so the waveform repeats).

Candidate models (subsets of stall categories) are compared by leave-one-anchor-out error;
the chosen model is saved and used to re-time emulator logs (retime_log()).

Run from the project root:  python scripts/timing/calibrate_timing.py
"""
import itertools
import json
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import numpy as np

from framework.firmware.firmware_aes_pipeline import FirmwareAESPipeline, MEASURED_SBOX_PEAKS
from framework.paths import TRACES_PATH, PLAINTEXTS_PATH, RESULTS_DIR
from framework.waveform.trace_synthesizer import instruction_class
from scripts.match_firmware_build import intermediates, measured_peaks, emulated_landmarks

KEY = np.frombuffer(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"), dtype=np.uint8)
DEVICE_ELF = os.path.join("target_firmware", "build", "tiny_aes_m0_device.elf")
OVERVIEW_OFFSET = 10000
RAM_BASE = 0x20000000
OUT_JSON = os.path.join(RESULTS_DIR, "timing", "timing_model.json")


# ----------------------------------------------------------------------------- categories
def event_categories(e):
    """Stall-candidate categories an instruction belongs to."""
    cats = {"instr"}
    cls = instruction_class(e)
    reads = [m for m in e["mem_events"] if m["access"] == "READ"]
    if any(m["address"] < RAM_BASE for m in reads):
        cats.add("flash_data")                 # data load from flash (literal pool, S-box, Rcon)
    if cls == "load_ram":
        cats.add("load_ram")
    if cls == "store":
        cats.add("store")
    if cls == "branch_taken":
        cats.add("branch_taken")
    if cls == "multi_transfer":
        cats.add("multi_transfer")
    if cls == "alu":
        cats.add("alu")
    if e["mnemonic"].split(".")[0] in ("muls", "mul"):
        cats.add("mul")
    if e["address"] % 4 == 2:
        cats.add("fetch_odd")                 # 16-bit instruction in the upper half of a word
    return cats


CATEGORIES = ["flash_data", "branch_taken", "load_ram", "store", "multi_transfer", "alu",
              "instr", "fetch_odd"]


def counts_before(log):
    """(n_events, n_cat) cumulative counts of each category strictly before each event."""
    M = np.array([[c in event_categories(e) for c in CATEGORIES] for e in log], float)
    return np.vstack([np.zeros(len(CATEGORIES)), np.cumsum(M, 0)[:-1]])


def retime_log(log, weights):
    """Return a copy of `log` with start/cumulative cycles including the modelled stalls."""
    w = np.array([weights.get(c, 0.0) for c in CATEGORIES])
    N = counts_before(log)
    extra = N @ w
    out = []
    for e, x in zip(log, extra):
        e2 = dict(e)
        e2["start_cycle"] = e["start_cycle"] + float(x)
        out.append(e2)
    # extra cycles of the last event itself
    last_extra = extra[-1] + sum(w[i] for i, c in enumerate(CATEGORIES) if c in event_categories(log[-1]))
    for e2, e in zip(out, log):
        e2["cumulative_cycle"] = e["cumulative_cycle"] + float(last_extra if e is log[-1] else 0)
    out[-1]["cumulative_cycle"] = log[-1]["cumulative_cycle"] + float(last_extra)
    return out


# ----------------------------------------------------------------------------- anchors
def round_starts_overview(overview, first_sbox, period_guess=16608, search=400, width=6000):
    """Measured sample of the first S-box lookup of rounds 1..10 by aligning each round to round 1."""
    ref = overview[first_sbox - 1000: first_sbox - 1000 + width]
    ref = (ref - ref.mean()) / ref.std()
    starts = [float(first_sbox)]
    for r in range(1, 10):
        guess = first_sbox + r * period_guess
        best, best_lag = -np.inf, 0
        for lag in range(-search, search + 1):
            s = guess - 1000 + lag
            seg = overview[s: s + width]
            if len(seg) < width:
                continue
            c = float(np.dot(ref, (seg - seg.mean()) / seg.std())) / width
            if c > best:
                best, best_lag = c, lag
        starts.append(float(guess + best_lag))
    return starts


def collect_anchors(log):
    traces = np.load(TRACES_PATH, mmap_mode="r")
    T = traces.shape[1]
    with open(PLAINTEXTS_PATH) as f:
        P = np.array([list(bytes.fromhex(l.strip())) for l in f if l.strip()], dtype=np.uint8)
    ark_v, sb_v, mc_v = intermediates(P)
    print("  CPA landmarks on measured traces (3000 traces)...")
    ark_meas = measured_peaks(ark_v, traces, (0, 2200), 3000)
    mc_meas = measured_peaks(mc_v, traces, (6300, T), 3000)
    ark_cyc, sb_cyc, mc_cyc, _, _ = emulated_landmarks(DEVICE_ELF, "g_buf", ark_v, sb_v, mc_v)

    anchors = []   # (type, label, emulated cycle, measured overview sample)
    for b in range(7, 16):
        if ark_cyc[b] is not None:
            anchors.append(("ARK", b, ark_cyc[b], ark_meas[b] + OVERVIEW_OFFSET))
    for b in range(16):
        if b in sb_cyc:
            anchors.append(("SB", b, sb_cyc[b], MEASURED_SBOX_PEAKS[b] + OVERVIEW_OFFSET))
    for b in range(16):
        if mc_cyc[b] is not None:
            anchors.append(("MC", b, mc_cyc[b], mc_meas[b] + OVERVIEW_OFFSET))

    # Round starts from the overview trace
    overview = np.load(os.path.join("data", "overview_trace.npy")).astype(float)
    first = MEASURED_SBOX_PEAKS[0] + OVERVIEW_OFFSET
    starts = round_starts_overview(overview, first)
    pipe_sbox = None
    sbox_cycles = [e["start_cycle"] for e in log for m in e["mem_events"]
                   if m["access"] == "READ" and m.get("_is_sbox")]
    return anchors, starts


# ----------------------------------------------------------------------------- fitting
def design(cycles, Ncnt, cats_idx, anchor_types=None, type_offsets=False):
    cols = [np.ones(len(cycles)), np.asarray(cycles, float)]
    cols += [Ncnt[:, i] for i in cats_idx]
    if type_offsets:
        for t in ("SB", "MC"):
            cols.append(np.array([1.0 if a == t else 0.0 for a in anchor_types]))
    return np.stack(cols, 1)


def fit(A, y):
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef, A @ coef - y


def loo_rmse(A, y):
    errs = []
    for i in range(len(y)):
        m = np.ones(len(y), bool); m[i] = False
        c, *_ = np.linalg.lstsq(A[m], y[m], rcond=None)
        errs.append(A[i] @ c - y[i])
    return float(np.sqrt(np.mean(np.square(errs))))


def main():
    print("Emulating full encryption of the device build...")
    pipe = FirmwareAESPipeline(KEY, elf_path=DEVICE_ELF, samples_per_cycle=15.6)
    with open(PLAINTEXTS_PATH) as f:
        P0 = np.array(list(bytes.fromhex(f.readline().strip())), dtype=np.uint8)
    log = pipe.run_trace_simulation(P0, max_instructions=0)["execution_log"]
    start_cycles = np.array([e["start_cycle"] for e in log], float)
    Ncnt_all = counts_before(log)
    sbox = pipe.sbox_addr
    sbox_ev = [i for i, e in enumerate(log) for m in e["mem_events"]
               if m["access"] == "READ" and sbox <= m["address"] < sbox + 256]
    sb_cyc = start_cycles[sbox_ev]
    gaps = np.diff(sb_cyc)
    cuts = np.where(gaps > 5 * np.median(gaps))[0]
    round_first_idx = [sbox_ev[0]] + [sbox_ev[c + 1] for c in cuts]
    print(f"  {len(log)} instructions, {int(log[-1]['cumulative_cycle'])} cycles, "
          f"{len(round_first_idx)} rounds")

    print("Collecting measured anchors...")
    anchors, starts = collect_anchors(log)
    print("  measured round starts (overview):", [round(s) for s in starts])
    print("  round-to-round differences:", np.diff(starts).tolist())
    for r in range(1, 10):
        anchors.append(("ROUND", r + 1, start_cycles[round_first_idx[r]], starts[r]))

    types = [a[0] for a in anchors]
    cyc = np.array([a[2] for a in anchors], float)
    y = np.array([a[3] for a in anchors], float)
    idx = np.searchsorted(start_cycles, cyc)            # event index of each anchor
    Ncnt = Ncnt_all[idx]

    results = []
    for k in range(0, 3):
        for subset in itertools.combinations(range(len(CATEGORIES)), k):
            if any(CATEGORIES[i] == "instr" for i in subset) and k > 1:
                pass
            for toff in (False, True):
                A = design(cyc, Ncnt, subset, types, toff)
                if np.linalg.matrix_rank(A) < A.shape[1]:
                    continue
                coef, res = fit(A, y)
                spc = coef[1]
                w = {CATEGORIES[i]: float(coef[2 + j] / spc) for j, i in enumerate(subset)}
                results.append({
                    "categories": [CATEGORIES[i] for i in subset], "type_offsets": toff,
                    "spc": float(spc), "offset": float(coef[0]), "weights": w,
                    "rmse": float(np.sqrt(np.mean(res ** 2))), "max_err": float(np.max(np.abs(res))),
                    "loo_rmse": loo_rmse(A, y),
                    "rmse_by_type": {t: float(np.sqrt(np.mean(res[np.array(types) == t] ** 2)))
                                     for t in ("ARK", "SB", "MC", "ROUND")},
                    "type_offset_values": ({t: float(v) for t, v in zip(("SB", "MC"), coef[2 + len(subset):])}
                                           if toff else {}),
                })
    results.sort(key=lambda r: r["loo_rmse"])
    print(f"\n{'model':44s}{'spc':>8}{'RMSE':>7}{'LOO':>7}{'max':>7}  ARK/SB/MC/ROUND rmse   weights (cycles/event)")
    for r in [x for x in results if not x["type_offsets"]][:12] + \
             [x for x in results if x["type_offsets"]][:4]:
        name = "+".join(r["categories"]) or "(clock only)"
        if r["type_offsets"]:
            name += " [+type offsets]"
        bt = "/".join(f"{r['rmse_by_type'][t]:.0f}" for t in ("ARK", "SB", "MC", "ROUND"))
        ws = ", ".join(f"{k}={v:+.2f}" for k, v in r["weights"].items())
        print(f"{name:44s}{r['spc']:>8.3f}{r['rmse']:>7.1f}{r['loo_rmse']:>7.1f}{r['max_err']:>7.1f}  {bt:22s} {ws}")
    base = next(x for x in results if not x["categories"] and not x["type_offsets"])
    print(f"\nBaseline (one clock, no stalls): RMSE {base['rmse']:.1f}, LOO {base['loo_rmse']:.1f} samples")

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump({"anchors": [{"type": a[0], "label": int(a[1]), "cycle": float(a[2]), "sample": float(a[3])}
                               for a in anchors],
                   "round_starts_overview": starts,
                   "models": results}, f, indent=2)
    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
