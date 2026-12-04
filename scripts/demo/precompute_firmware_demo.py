"""
Precompute the "upload a firmware -> synthetic trace -> leakage -> key" demo.

For each firmware build we:
  1. emulate it (no hardware) to get the instruction stream and timing;
  2. TRANSFER the device-calibrated pulses (shared waveform + key leakage), learned once on
     the real device, onto that firmware's instructions -- no re-measurement;
  3. synthesize round-1 traces for random plaintexts and run CPA to recover the AES key;
  4. record where each byte leaks (CPA |r| vs sample) and a guessing-entropy-vs-traces curve.

The device build additionally runs CPA on the REAL measured traces, as a validation anchor.

Output: results/demo/firmware_demo_cache.npz (+ firmware_demo_meta.json).
The Streamlit viewer (dashboard/firmware_demo_app.py) only loads and plots.

Run:  python -u scripts/demo/precompute_firmware_demo.py [--n 300] [--n-real 1000]
"""
import argparse
import ast
import json
import os
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import numpy as np
from scipy.signal import oaconvolve

from framework.firmware.firmware_aes_pipeline import FirmwareAESPipeline
from framework.paths import TRACES_PATH, PLAINTEXTS_PATH, RESULTS_DIR
from framework.waveform.full_trace_simulator import (FullTraceSimulator, stamp, conv_lag, DATASET_OFFSET)
from framework.waveform.data_leakage_model import DataLeakageModel, switching_features

KEY = np.frombuffer(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"), dtype=np.uint8)
OUT_DIR = os.path.join(RESULTS_DIR, "demo")
BUILD = os.path.join("target_firmware", "build")

# (key, elf basename, short label, description).  "device" is the calibrated build with real traces.
FIRMWARES = [
    ("device", "tiny_aes_m0_device.elf", "Device build (-Os)",
     "The calibrated reference: tiny-AES, gcc 7.2.1 -Os. Has real measured traces."),
    ("O0", "tiny_aes_m0_O0.elf", "tiny-AES -O0",
     "Unoptimised build: ~30k instructions, very different machine code."),
    ("O1", "tiny_aes_m0_O1.elf", "tiny-AES -O1", "Lightly optimised build."),
    ("O2", "tiny_aes_m0_O2.elf", "tiny-AES -O2", "Optimised build."),
    ("O3", "tiny_aes_m0_O3.elf", "tiny-AES -O3",
     "Aggressively optimised: ~4k instructions, tightest timing."),
]

SBOX = np.array([
0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16], np.uint8)
HW = np.array([bin(x).count("1") for x in range(256)], float)


def load_libraries():
    sh = np.load(os.path.join("profiles", "full_trace_simulator.npz"), allow_pickle=True)
    names = [str(x) for x in sh["shared_train_names"]]
    ws = sh["shared_w"]; nb = 41
    shared = {"const": float(ws[0]), "pulse_w": {nm: ws[1 + i * nb:1 + (i + 1) * nb] for i, nm in enumerate(names)},
              "names": names, "noise_kernel": sh["noise_kernel"], "noise_std": float(sh["noise_std"])}
    lk = np.load(os.path.join("profiles", "data_leakage_v2.npz"), allow_pickle=True)
    blocks = ast.literal_eval(str(lk["blocks"])); w = lk["w"]; nbl = 56
    pmap = {}
    for k, off in blocks.items():
        g, f = k.rsplit("|", 1)
        pmap[(g, int(f))] = w[off:off + nbl]
    return shared, pmap


def build_shared(sim, shared_lib):
    """Transfer the calibrated shared pulses onto this firmware's instruction stream."""
    n = sim.n_total
    names = shared_lib["names"]
    pulse_full = {nm: sim.shared_B @ shared_lib["pulse_w"][nm] for nm in names}
    named = [nm for nm in names if nm not in ("clock", "other") and not nm.startswith("ctx:")]
    trains = {"clock": stamp(n, sim.off + sim.spc * np.arange(sim.n_cycles))}
    for g in named:
        trains[g] = stamp(n, sim.pos[sim.groups_ev == g])
    trains["other"] = stamp(n, sim.pos[~np.isin(sim.groups_ev, named)])
    cls = np.array(sim.classes)
    pair = np.array([f"{a}>{b}" for a, b in zip(np.concatenate([["start"], cls[:-1]]), cls)])
    for nm in names:
        if nm.startswith("ctx:"):
            trains[nm] = stamp(n, sim.pos[pair == nm[4:]])
    shared = np.full(n, shared_lib["const"])
    for nm, tr in trains.items():
        if nm in pulse_full:
            shared += conv_lag(tr, pulse_full[nm], sim.shared_lags)
    return shared


def build_leak_model(ref_log, positions, D_train, lo, hi, pmap):
    m = DataLeakageModel(ref_log, positions, lags=(-90, 130)).prepare(D_train, lo, hi)
    m.w = np.zeros(len(m.blocks) * m.nb)
    hit = 0
    for (g, f), off in m.blocks.items():
        if (g, f) in pmap:
            m.w[off:off + m.nb] = pmap[(g, f)]; hit += 1
    return m, hit, len(m.blocks)


def coloured_noise(n, rng, kern, std):
    white = rng.normal(0, 1, n + len(kern) - 1)
    return oaconvolve(white, kern, mode="valid")[:n] * std


def cpa_scores(T, PT, byte, guesses=np.arange(256)):
    """Max-over-time |corr| for every key guess of one byte.  Returns (256,) and the
    per-sample |corr| trace at the best (max-score) guess row is available via full matrix."""
    Tc = T - T.mean(0)
    ss = np.sum(Tc ** 2, 0) + 1e-12
    H = HW[SBOX[(PT[:, byte][:, None] ^ guesses[None, :])]]        # (N,256)
    Hc = H - H.mean(0)
    R = (Hc.T @ Tc) / np.sqrt((np.sum(Hc ** 2, 0)[:, None]) * ss[None, :] + 1e-30)  # (256, W)
    return np.max(np.abs(R), axis=1), R


def recover(T, PT, key):
    rec = np.zeros(16, np.uint8); ranks = np.zeros(16, int); loc = []
    for b in range(16):
        score, R = cpa_scores(T, PT, b)
        rec[b] = int(np.argmax(score))
        ranks[b] = int(np.sum(score > score[key[b]]))
        loc.append(np.abs(R[key[b]]))                              # |corr| trace at the true key
    return rec, ranks, np.array(loc)


def ge_curve(T, PT, key, checkpoints):
    out = []
    for N in checkpoints:
        if N > len(T):
            break
        _, ranks, _ = recover(T[:N], PT[:N], key)
        out.append((int(N), float(np.mean(ranks))))
    return out


def ds(a, step):
    return np.asarray(a)[::step]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--n-real", type=int, default=1000)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    shared_lib, pmap = load_libraries()
    rng = np.random.default_rng(0)
    PT = rng.integers(0, 256, (args.n, 16)).astype(np.uint8)
    checkpoints = [10, 25, 50, 75, 100, 150, 200, 250, 300]

    cache = {}
    meta = {"key_hex": KEY.tobytes().hex().upper(), "n_synthetic": args.n, "firmwares": []}

    for fwkey, elfname, label, desc in FIRMWARES:
        elf = os.path.join(BUILD, elfname)
        if not os.path.exists(elf):
            print(f"skip {fwkey}: {elf} missing"); continue
        print(f"\n=== {fwkey} ({label}) ===", flush=True)
        pipe = FirmwareAESPipeline(KEY, elf_path=elf, samples_per_cycle=15.6237)
        tt = time.time()
        logs = [pipe.run_trace_simulation(PT[i], max_instructions=0)["execution_log"] for i in range(args.n)]
        cyc = int(pipe.run_trace_simulation(PT[0])["total_cycles"])
        print(f"  emulated {args.n} runs in {time.time()-tt:.0f}s  instrs={len(logs[0])} cycles={cyc}")

        sbox = pipe.sbox_addr
        first_sb = next(e["start_cycle"] for e in logs[0] for m in e["mem_events"]
                        if m["access"] == "READ" and sbox <= m["address"] < sbox + 256)
        sim = FullTraceSimulator(logs[0], first_sb)
        shared = build_shared(sim, shared_lib)

        sb_pos = []
        for e in logs[0]:
            for m in e["mem_events"]:
                if m["access"] == "READ" and sbox <= m["address"] < sbox + 256:
                    sb_pos.append(sim.off + sim.spc * e["start_cycle"])
        sb_pos = np.array(sb_pos[:16])
        lo = int(sb_pos.min()) - 150; hi = int(sb_pos.max()) + 250
        W = hi - lo

        X = np.stack([switching_features(lg) for lg in logs])
        feat_mean = X.mean(0); D = X - feat_mean
        m, hit, nblk = build_leak_model(logs[0], sim.pos, D, lo, hi, pmap)
        print(f"  window [{lo},{hi}] W={W}  leakage groups matched {hit}/{nblk}")

        nk, ns = shared_lib["noise_kernel"], shared_lib["noise_std"]
        T = np.empty((args.n, W), np.float64)
        d0 = None
        for i in range(args.n):
            d = m.predict(D[i], sim.n_total, lo, hi)
            if i == 0:
                d0 = d
            T[i] = shared[lo:hi] + d + coloured_noise(W, rng, nk, ns)

        rec, ranks, loc = recover(T, PT, KEY)
        ge = ge_curve(T, PT, KEY, checkpoints)
        ok = int(np.sum(rec == KEY))
        print(f"  SYNTHETIC CPA: {ok}/16 recovered  (mean rank {np.mean(ranks):.1f})")

        # x-axis in dataset coordinates (overview - 10000), like the round-1 demo
        dax = (np.arange(lo, hi) - DATASET_OFFSET)
        full_step = 4; loc_step = max(1, W // 1200)
        cache[f"{fwkey}_full"] = ds(shared, full_step).astype(np.float32)
        cache[f"{fwkey}_full_step"] = np.array(full_step)
        cache[f"{fwkey}_r1_x"] = ds(dax, loc_step).astype(np.int32)
        cache[f"{fwkey}_r1_clean"] = ds(shared[lo:hi] + d0, loc_step).astype(np.float32)
        cache[f"{fwkey}_r1_noisy"] = ds(T[0], loc_step).astype(np.float32)
        cache[f"{fwkey}_r1_pt"] = PT[0]
        cache[f"{fwkey}_sbox_ds"] = (sb_pos - DATASET_OFFSET).astype(np.float32)
        cache[f"{fwkey}_loc"] = loc[:, ::loc_step].astype(np.float32)
        cache[f"{fwkey}_recovered"] = rec
        cache[f"{fwkey}_ranks"] = ranks.astype(np.int32)
        cache[f"{fwkey}_ge_N"] = np.array([g[0] for g in ge], np.int32)
        cache[f"{fwkey}_ge"] = np.array([g[1] for g in ge], np.float32)

        fw_meta = {"key": fwkey, "label": label, "desc": desc, "instrs": int(len(logs[0])),
                   "cycles": cyc, "window": [int(lo), int(hi)], "groups_matched": [int(hit), int(nblk)],
                   "recovered": ok, "mean_rank": float(np.mean(ranks)), "has_real": False}

        # ---- device: validate on REAL measured traces ----
        if fwkey == "device":
            with open(PLAINTEXTS_PATH) as f:
                Pr = np.array([list(bytes.fromhex(l.strip())) for l in f if l.strip()], np.uint8)
            traces = np.load(TRACES_PATH, mmap_mode="r")
            nr = min(args.n_real, len(traces))
            dlo, dhi = lo - DATASET_OFFSET, hi - DATASET_OFFSET
            Tr = np.asarray(traces[:nr, dlo:dhi], np.float64)
            rrec, rranks, rloc = recover(Tr, Pr[:nr], KEY)
            rge = ge_curve(Tr, Pr[:nr], KEY, [c for c in checkpoints if c <= nr] + [500, nr])
            rok = int(np.sum(rrec == KEY))
            print(f"  REAL CPA ({nr} traces): {rok}/16 recovered")
            cache["device_real_r1"] = ds(Tr[0], loc_step).astype(np.float32)
            cache["device_real_loc"] = rloc[:, ::loc_step].astype(np.float32)
            cache["device_real_recovered"] = rrec
            cache["device_real_ranks"] = rranks.astype(np.int32)
            cache["device_real_ge_N"] = np.array([g[0] for g in rge], np.int32)
            cache["device_real_ge"] = np.array([g[1] for g in rge], np.float32)
            fw_meta["has_real"] = True
            fw_meta["recovered_real"] = rok
            fw_meta["n_real"] = int(nr)

        meta["firmwares"].append(fw_meta)

    np.savez_compressed(os.path.join(OUT_DIR, "firmware_demo_cache.npz"), **cache)
    json.dump(meta, open(os.path.join(OUT_DIR, "firmware_demo_meta.json"), "w"), indent=2)
    print(f"\nSaved results/demo/firmware_demo_cache.npz + firmware_demo_meta.json "
          f"({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
