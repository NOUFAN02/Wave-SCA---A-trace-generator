"""
Step 4b: ELMO's PUBLISHED Cortex-M0 leakage model (coefficients unchanged) on our firmware.

ELMO (McCann, Oswald, Whitnall, USENIX Security 2017; github.com/sca-research/ELMO) gives one
modelled "differential voltage" per instruction:

    v = constant[type] + sum_i Op1[i]*op1_bit_i + Op2[i]*op2_bit_i            (32 bits each)
      + BitFlip1[i]*flip1_i + BitFlip2[i]*flip2_i                              (vs previous instr.)
      + PrvInstr[type_prev] + SubInstr[type_next]
      + HW/HD(op1, op2) x previous / subsequent instruction type terms
      + bit-pair interactions of op1, op2, flip1, flip2                        (496 pairs each)

types: 0 ALU, 1 shift, 2 store, 3 load, 4 multiply; other instructions are not profiled (5, v = 0
in our use; ELMO maps them to type 0 with zero operands).
Operands follow ELMO's emulator: ALU op1 = first source, op2 = second source / immediate;
shifts op1 = result, op2 = shift amount; loads op1 = old destination, op2 = loaded value;
stores op1 = old memory value, op2 = stored value; muls op1 = rd, op2 = rm.
The coefficients were fitted by the ELMO authors on THEIR STM32F0 board, so absolute values and
pulse shape are unknown for our setup. To turn ELMO's per-instruction values into our traces we
fit only: one generic pulse shape + scale for the shared part and one for the leakage part
(same timing, training traces and protocol as our model). The ELMO coefficients themselves are
not changed.

Run from the project root (needs coeffs.txt from the ELMO repository, see --coeffs):
    python -u scripts/baseline/elmo_published.py --coeffs <path to ELMO coeffs.txt>
"""
import argparse
import json
import os
import re
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import numpy as np
from scipy.signal import oaconvolve

from framework.firmware.firmware_aes_pipeline import FirmwareAESPipeline
from framework.firmware.firmware_image import load_firmware
from framework.paths import TRACES_PATH, PLAINTEXTS_PATH, RESULTS_DIR
from framework.waveform.full_trace_simulator import (FullTraceSimulator, DATASET_OFFSET, FIRST_SBOX_OVERVIEW,
                                                      ROUND_PERIOD, stamp)
from scripts.match_firmware_build import intermediates
from scripts.simulator.round1_leakage_test import round_key1, compare, summarize
from scripts.baseline.cycle_level_baseline import (conv_lag, ridge, r2, BASIS, LAGS, noise_from)

KEY = np.frombuffer(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"), dtype=np.uint8)
DEVICE_ELF = os.path.join("target_firmware", "build", "tiny_aes_m0_device.elf")
OUT_DIR = os.path.join(RESULTS_DIR, "baseline")
CACHE = os.path.join(OUT_DIR, "elmo_values.npz")
FIT_WIN = (10150, 24850)
TRAIN_POOL = 6000

ALU = {"adds", "add", "subs", "sub", "eors", "ands", "orrs", "bics", "movs", "mov", "cmp", "cmn", "mvns",
       "rsbs", "negs", "tst", "adcs", "sbcs"}
SHIFT = {"lsls", "lsrs", "asrs", "rors"}
MUL = {"muls", "mul"}


# ----------------------------------------------------------------------------- coefficients
def load_coeffs(path):
    rows = [list(map(float, l.split()[:5])) for l in open(path) if l.strip()]
    rows = np.array(rows[:-1])                          # last line = effect size (unused)
    sizes = [("constant", 1), ("PrvInstr", 4), ("SubInstr", 4), ("Op1", 32), ("Op2", 32), ("BF1", 32),
             ("BF2", 32), ("HWOp1Prv", 4), ("HWOp2Prv", 4), ("HDOp1Prv", 4), ("HDOp2Prv", 4),
             ("HWOp1Sub", 4), ("HWOp2Sub", 4), ("HDOp1Sub", 4), ("HDOp2Sub", 4),
             ("Op1_int", 496), ("Op2_int", 496), ("BF1_int", 496), ("BF2_int", 496)]
    out, i = {}, 0
    for name, k in sizes:
        out[name] = rows[i:i + k]; i += k
    assert i == len(rows), (i, len(rows))
    # bit-pair interactions -> symmetric 32x32 matrices per type (upper triangle i<j, ELMO order)
    iu = np.triu_indices(32, 1)
    for name in ("Op1_int", "Op2_int", "BF1_int", "BF2_int"):
        M = np.zeros((5, 32, 32))
        for t in range(5):
            M[t][iu] = out[name][:, t]
        out[name] = M
    return out


# ----------------------------------------------------------------------------- operands
REG = re.compile(r"\br([0-7])\b")
IMM = re.compile(r"#(-?(?:0x[0-9a-fA-F]+|\d+))")


def elmo_type(m):
    if m in ALU:
        return 0
    if m in SHIFT:
        return 1
    if m.startswith("str"):
        return 2
    if m.startswith("ldr"):
        return 3
    if m in MUL:
        return 4
    return 5


def elmo_operands(log):
    """(types, op1, op2) per instruction, following ELMO's operand definitions."""
    E = len(log)
    types = np.full(E, 5, np.int8)
    op1 = np.zeros(E, np.uint64); op2 = np.zeros(E, np.uint64)
    pre = {f"r{r}": 0 for r in range(8)}
    if log:
        for k, t in log[0]["reg_transitions"].items():
            if k in pre:
                pre[k] = t["old"]
    mem = {}
    for i, e in enumerate(log):
        m = e["mnemonic"].split(".")[0]
        t = elmo_type(m)
        types[i] = t
        regs = [f"r{x}" for x in REG.findall(e["op_str"].split("[")[0])]
        imm = IMM.findall(e["op_str"])
        immv = int(imm[0], 0) & 0xFFFFFFFF if imm else None
        post = e["registers"]
        if t == 0:
            if m in ("movs", "mov") and immv is not None:
                a, b = pre.get(regs[0], 0), immv
            elif m in ("movs", "mov"):
                a = pre.get(regs[1], 0) if len(regs) > 1 else 0; b = a
            elif len(regs) >= 3:
                a, b = pre.get(regs[1], 0), pre.get(regs[2], 0)
            elif len(regs) == 2 and immv is not None:
                a, b = pre.get(regs[1], 0), immv
            elif len(regs) == 2:
                a, b = pre.get(regs[0], 0), pre.get(regs[1], 0)
            else:
                a, b = pre.get(regs[0], 0) if regs else 0, immv or 0
        elif t == 1:
            a = post.get(regs[0], 0) if regs else 0
            b = immv if immv is not None else (pre.get(regs[-1], 0) & 0xFF if len(regs) > 1 else 0)
        elif t == 3:
            a = pre.get(regs[0], 0) if regs else 0
            rd = [x for x in e["mem_events"] if x["access"] == "READ"]
            b = (rd[0]["value"] & ((1 << (8 * rd[0]["size"])) - 1)) if rd else 0
        elif t == 2:
            wr = [x for x in e["mem_events"] if x["access"] == "WRITE"]
            if wr:
                w = wr[0]; mask = (1 << (8 * w["size"])) - 1
                a = mem.get((w["address"], w["size"]), 0); b = w["value"] & mask
            else:
                a = b = 0
        elif t == 4:
            a = pre.get(regs[0], 0) if regs else 0
            b = pre.get(regs[-1], 0) if regs else 0
        else:
            a = b = 0
        op1[i], op2[i] = a & 0xFFFFFFFF, b & 0xFFFFFFFF
        for x in e["mem_events"]:
            mask = (1 << (8 * x["size"])) - 1
            mem[(x["address"], x["size"])] = x["value"] & mask
        pre = dict(post)
    return types, op1, op2


def bits(v):
    return ((v[:, None] >> np.arange(32, dtype=np.uint64)[None, :]) & 1).astype(np.float64)


def elmo_values(log, C, types=None):
    t, a, b = elmo_operands(log)
    E = len(t)
    prof = t < 5
    tt = np.where(prof, t, 0).astype(int)
    B1, B2 = bits(a), bits(b)
    F1 = np.vstack([np.zeros((1, 32)), np.abs(np.diff(B1, axis=0))])   # bit flips vs previous instr.
    F2 = np.vstack([np.zeros((1, 32)), np.abs(np.diff(B2, axis=0))])
    hw1, hw2 = B1.sum(1), B2.sum(1); hd1, hd2 = F1.sum(1), F2.sum(1)
    prv = np.r_[5, t[:-1]]; sub = np.r_[t[1:], 5]
    prv1 = np.zeros((E, 4)); sub1 = np.zeros((E, 4))
    for k in range(4):                                                   # one-hot of types 1..4
        prv1[:, k] = prv == k + 1; sub1[:, k] = sub == k + 1
    sel = lambda name: C[name][:, tt].T                                   # (E, k)
    v = C["constant"][0, tt]
    v = v + np.sum(sel("PrvInstr") * prv1, 1) + np.sum(sel("SubInstr") * sub1, 1)
    v = v + np.sum(sel("Op1") * B1, 1) + np.sum(sel("Op2") * B2, 1)
    v = v + np.sum(sel("BF1") * F1, 1) + np.sum(sel("BF2") * F2, 1)
    v = v + np.sum(sel("HWOp1Prv") * prv1, 1) * hw1 + np.sum(sel("HWOp2Prv") * prv1, 1) * hw2
    v = v + np.sum(sel("HDOp1Prv") * prv1, 1) * hd1 + np.sum(sel("HDOp2Prv") * prv1, 1) * hd2
    v = v + np.sum(sel("HWOp1Sub") * sub1, 1) * hw1 + np.sum(sel("HWOp2Sub") * sub1, 1) * hw2
    v = v + np.sum(sel("HDOp1Sub") * sub1, 1) * hd1 + np.sum(sel("HDOp2Sub") * sub1, 1) * hd2
    for name, X in (("Op1_int", B1), ("Op2_int", B2), ("BF1_int", F1), ("BF2_int", F2)):
        Mt = C[name][tt]                                                 # (E, 32, 32), upper triangle
        v = v + np.einsum("ei,eij,ej->e", X, Mt, X)
    return np.where(prof, v, 0.0)


# ----------------------------------------------------------------------------- fitting
def fit_pulse(trains_scaled, y, rows, alpha=1e-3):
    """Generic pulse h (and intercept) for a fixed combined impulse train."""
    X = np.stack([conv_lag(trains_scaled, BASIS[:, j])[rows] for j in range(BASIS.shape[1])], 1)
    X = np.hstack([np.ones((rows.sum(), 1)), X])
    w = ridge(X.T @ X, X.T @ y[rows], alpha)
    return w[0], BASIS @ w[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coeffs", required=True, help="ELMO coeffs.txt (STM32F0 Cortex-M0 model)")
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    C = load_coeffs(args.coeffs)
    with open(PLAINTEXTS_PATH) as f:
        P = np.array([list(bytes.fromhex(l.strip())) for l in f if l.strip()], dtype=np.uint8)
    traces = np.load(TRACES_PATH, mmap_mode="r")
    c = np.load(os.path.join(RESULTS_DIR, "simulator", "emulated_features_v2.npz"))
    train_idx, test_idx = c["train_idx"], c["test_idx"]

    pipe = FirmwareAESPipeline(KEY, elf_path=DEVICE_ELF, samples_per_cycle=15.6)
    ref_log = pipe.run_trace_simulation(P[0], max_instructions=0)["execution_log"]
    t_ref, _, _ = elmo_operands(ref_log)
    print("ELMO instruction types in the encryption:",
          {k: int(np.sum(t_ref == i)) for i, k in enumerate(["ALU", "shift", "store", "load", "mul", "not profiled"])})

    if os.path.exists(CACHE):
        cc = np.load(CACHE); V_tr, V_te = cc["train"], cc["test"]
        print("Loaded cached ELMO values.")
    else:
        print("Emulating and evaluating ELMO's model per instruction...", flush=True)
        def run(idx):
            out = []
            for k, i in enumerate(idx):
                out.append(elmo_values(pipe.run_trace_simulation(P[i], max_instructions=0)["execution_log"], C))
                if (k + 1) % 250 == 0:
                    print(f"    {k + 1}/{len(idx)}", flush=True)
            return np.stack(out).astype(np.float32)
        V_tr, V_te = run(train_idx), run(test_idx)
        np.savez(CACHE, train=V_tr, test=V_te)

    sbox = pipe.sbox_addr
    first_sb = next(e["start_cycle"] for e in ref_log for m in e["mem_events"]
                    if m["access"] == "READ" and sbox <= m["address"] < sbox + 256)
    sim = FullTraceSimulator(ref_log, first_sb)
    n = sim.n_total
    lo, hi = FIT_WIN
    dlo, dhi = lo - DATASET_OFFSET, hi - DATASET_OFFSET
    mean = np.zeros(traces.shape[1])
    for s in range(0, TRAIN_POOL, 1000):
        mean += np.asarray(traces[s:s + 1000], np.float64).sum(0)
    mean /= TRAIN_POOL
    y = np.zeros(n); y[DATASET_OFFSET:DATASET_OFFSET + len(mean)] = mean
    overview = np.load(os.path.join("data", "overview_trace.npy")).astype(float)

    # ---- shared: mean ELMO value per instruction, generic pulse; clock gets the same pulse
    vbar = V_tr.mean(0).astype(np.float64)
    clock = stamp(n, sim.off + sim.spc * np.arange(sim.n_cycles))
    tr_v = stamp(n, sim.pos, vbar)
    win = np.zeros(n, bool); win[lo:hi] = True
    blk = ((np.arange(n) - lo) // 500) % 2 == 0

    def fit_shared(rows, iters=6):
        a_clk, a_v = 1.0, 1.0 / (np.std(vbar) + 1e-12)
        for _ in range(iters):
            c0, h = fit_pulse(a_clk * clock + a_v * tr_v, y, rows)
            X = np.stack([np.ones(rows.sum()), conv_lag(clock, h)[rows], conv_lag(tr_v, h)[rows]], 1)
            w = ridge(X.T @ X, X.T @ y[rows], 1e-6)
            c0, a_clk, a_v = w
        return lambda: c0 + conv_lag(a_clk * clock + a_v * tr_v, h)

    held = r2(fit_shared(win & blk)()[win & ~blk], y[win & ~blk])
    p = fit_shared(win)()
    end = int(sim.off + sim.spc * sim.n_cycles) + 50
    rounds = []
    for r in range(10):
        s0 = int(FIRST_SBOX_OVERVIEW - 4300 + r * ROUND_PERIOD)
        s1 = s0 + ROUND_PERIOD if r < 9 else end
        rounds.append({"round": r + 1, "r": float(np.corrcoef(p[s0:s1], overview[s0:s1])[0, 1]),
                       "r2": r2(p[s0:s1], overview[s0:s1])})
    m_r = float(np.mean([x["r"] for x in rounds[1:]])); m_r2 = float(np.mean([x["r2"] for x in rounds[1:]]))
    print(f"ELMO shared: round-1 held-out R2 = {held:.3f}; rounds 2-10: r = {m_r:.3f}, R2 = {m_r2:.3f}")

    # ---- leakage: deviation of ELMO value from its per-instruction mean, generic leak pulse
    L_tr = (V_tr - vbar).astype(np.float64); L_te = (V_te - vbar).astype(np.float64)
    Y_tr = np.asarray(traces[train_idx, dlo:dhi], np.float64) - mean[dlo:dhi]
    M = LAGS[-1] + 2; origin = lo - M; m = (hi - lo) + M + (-LAGS[0]) + 2
    selv = (sim.pos >= lo - LAGS[-1] - 2) & (sim.pos < hi - LAGS[0] + 2)
    pl = sim.pos[selv] - origin
    cut = lambda x: x[M:M + hi - lo]

    def fit_leak(mask):
        nb = BASIS.shape[1]
        A = np.zeros((nb, nb)); b = np.zeros(nb)
        for l, yy in zip(L_tr, Y_tr):
            tr = stamp(m, pl, l[selv])
            X = np.stack([cut(conv_lag(tr, BASIS[:, j])) for j in range(nb)], 1)[mask]
            A += X.T @ X; b += X.T @ yy[mask]
        return BASIS @ ridge(A, b, 1e-3)

    def predict_leak(h, l):
        return cut(conv_lag(stamp(m, pl, l[selv]), h))

    print("Fitting ELMO leakage pulse...", flush=True)
    h_l = fit_leak(np.ones(hi - lo, bool))
    res = np.stack([Y_tr[i] - predict_leak(h_l, L_tr[i]) for i in range(300)])
    nk, nstd = noise_from(res)
    Y_te = np.asarray(traces[test_idx, dlo:dhi], np.float64) - mean[dlo:dhi]
    pred = np.stack([predict_leak(h_l, l) for l in L_te])
    ve = float(1 - np.sum((Y_te - pred) ** 2) / np.sum(Y_te ** 2))
    per_sample = 1 - np.sum((Y_te - pred) ** 2, 0) / np.sum(Y_te ** 2, 0)
    print(f"ELMO leakage: held-out variance explained {ve * 100:.2f}% (best sample {per_sample.max() * 100:.1f}%)")

    def synth(h, seed):
        rng = np.random.default_rng(seed)
        out = []
        for l in L_te:
            w = rng.normal(0, 1, (hi - lo) + len(nk) - 1)
            out.append(p[lo:hi] + predict_leak(h, l) + oaconvolve(w, nk, mode="valid")[:hi - lo] * nstd)
        return np.stack(out)

    Pt = P[test_idx]
    ark0, sbv, mc = intermediates(Pt)
    ops = {"ARK0": ark0, "SB": sbv, "MC": mc, "ARK1": mc ^ round_key1(KEY)[None, :]}
    real = np.asarray(traces[test_idx, dlo:dhi], np.float64)
    syn = synth(h_l, 7)
    print("Round-1 per-operation leakage (ELMO published coefficients):")
    res_ops = {k: {"summary": summarize(k, compare(k, v, real, syn, lo)[0])} for k, v in ops.items()}

    img = load_firmware(DEVICE_ELF)
    xt = img.symbols["xtime"]
    in_r1 = (sim.pos >= lo) & (sim.pos < hi)
    is_xt = np.array([xt.address <= (e["address"] & ~1) < xt.address + xt.size for e in ref_log])
    mcp = sim.pos[in_r1 & is_xt]
    mc_lo, mc_hi = int(mcp.min()) - 150, int(mcp.max()) + 150
    mask = np.ones(hi - lo, bool); mask[mc_lo - lo:mc_hi - lo] = False
    print("Leave-MixColumns-out (ELMO): refit the leak pulse without MixColumns...", flush=True)
    syn_lo = synth(fit_leak(mask), 7)
    res_lo = {k: {"summary": summarize(k, compare(k, ops[k], real, syn_lo, lo)[0])} for k in ("MC", "SB")}

    with open(os.path.join(OUT_DIR, "elmo_published.json"), "w") as f:
        json.dump({"description": "ELMO published STM32F0 coefficients (unchanged); fitted only: generic pulse "
                                  "shapes and scales for shared and leakage parts",
                   "shared": {"round1_heldout_r2": held, "rounds": rounds, "rounds2_10_mean": {"r": m_r, "r2": m_r2}},
                   "leakage": {"heldout_variance_explained": ve, "heldout_best_sample": float(per_sample.max()),
                               "ops": res_ops, "leave_mixcolumns_out": res_lo},
                   "instruction_types": {k: int(np.sum(t_ref == i)) for i, k in
                                         enumerate(["ALU", "shift", "store", "load", "mul", "not_profiled"])},
                   "seconds": time.time() - t0}, f, indent=2)
    print(f"Saved results/baseline/elmo_published.json ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
