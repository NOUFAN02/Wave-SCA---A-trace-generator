"""
Side-channel equivalence of synthetic and real traces in the round-1 S-box region.

Synthetic traces are produced exactly as by the tool (device profile + trace generator)
for HELD-OUT plaintexts (traces 6000+; the profile was trained on traces 0-5999), and
compared with the real traces of the same plaintexts:

  1. Attack effort  - CPA success rate vs. number of traces (random subsets)
  2. TVLA           - specific Welch t-test (HW(S-box out) > 4 vs < 4), t-profiles
  3. SNR            - per-sample SNR with HW(S-box out) classes
  4. Leave-one-column-out - refit the model WITHOUT the last S-box column (bytes 3,7,11,15)
                       and predict that column
  5. Noise          - residual statistics of real traces vs. the model's Gaussian noise

Run from the project root:  python scripts/validate_sbox_equivalence.py [--n 2000]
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from framework.firmware.firmware_aes_pipeline import FirmwareAESPipeline, MEASURED_SBOX_PEAKS, FIRST_SBOX_SAMPLE
from framework.models.aes import SBOX, HW_LUT
from framework.paths import TRACES_PATH, PLAINTEXTS_PATH, RESULTS_DIR
from framework.waveform.device_profile import DeviceProfile
from framework.waveform.firmware_trace_generator import FirmwareTraceGenerator
from framework.waveform.trace_synthesizer import InstructionTraceSynthesizer

KEY = np.frombuffer(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF"), dtype=np.uint8)
WIN = (2150, 6300)
PROFILE = os.path.join("profiles", "cortex_m0_setup.npz")
TRACE_COUNTS = [5, 10, 15, 20, 30, 40, 50, 75, 100, 150, 200]
REPS = 30
CPA_HALF = 60            # CPA search window: measured peak +- 60 samples
LOCO_FIT_END, LOCO_EVAL = 5380, (5420, 6300)   # leave-one-column-out split
COL3 = [3, 7, 11, 15]


def ranks_of_true_key(T, H, true_k, subsets):
    """Rank (1 = best) of the true key for CPA on each subset of rows."""
    out = []
    for idx in subsets:
        h = H[idx] - H[idx].mean(0); t = T[idx] - T[idx].mean(0)
        c = (h.T @ t) / (np.sqrt((h ** 2).sum(0))[:, None] * np.sqrt((t ** 2).sum(0))[None, :] + 1e-30)
        score = np.abs(c).max(1)
        out.append(int((score > score[true_k]).sum()) + 1)
    return np.array(out)


def welch_t(a, b):
    return (a.mean(0) - b.mean(0)) / np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))


def snr(T, labels):
    classes = np.unique(labels)
    means = np.stack([T[labels == c].mean(0) for c in classes])
    w = np.array([(labels == c).sum() for c in classes], float)
    signal = np.average((means - np.average(means, axis=0, weights=w)) ** 2, axis=0, weights=w)
    noise = np.average(np.stack([T[labels == c].var(0) for c in classes]), axis=0, weights=w)
    return signal / noise


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args()
    t_start = time.time()
    rng = np.random.default_rng(21)
    lo, hi = WIN

    with open(PLAINTEXTS_PATH) as f:
        pts = np.array([list(bytes.fromhex(l.strip())) for l in f if l.strip()], dtype=np.uint8)
    measured = np.load(TRACES_PATH, mmap_mode="r")
    T_full = measured.shape[1]
    test_idx = np.arange(6000, 6000 + args.n)
    P = pts[test_idx]
    sbox_out = SBOX[P ^ KEY]                     # (N, 16)
    hw = HW_LUT[sbox_out].astype(np.float64)

    # ---------------- synthetic traces via the tool's generator -------------------------
    print(f"[0] Emulating {args.n} held-out plaintexts and generating synthetic traces...")
    pipe = FirmwareAESPipeline(KEY)
    n_instr = pipe.instructions_until_sample(pts[0], T_full + 100)
    logs = [pipe.run_trace_simulation(p, n_instr)["execution_log"] for p in P]
    ref = [pipe.run_trace_simulation(rng.integers(0, 256, 16, dtype=np.uint8), n_instr)["execution_log"]
           for _ in range(32)]
    profile = DeviceProfile.load(PROFILE)
    gen = FirmwareTraceGenerator(profile)
    c0 = pipe.round1_sbox_lookups(logs[0])[0]["start_cycle"]
    pre = FIRST_SBOX_SAMPLE - c0 * profile.samples_per_cycle   # tool sample == measured sample
    clean = np.empty((args.n, hi - lo))
    for b in range(0, args.n, 200):
        out, _ = gen.synthesize(logs[b:b + 200], ref, pre_trigger=pre, noise=False)
        clean[b:b + 200] = out[:, lo:hi]
    synth = clean + np.stack([gen.noise(hi - lo, rng) for _ in range(args.n)])  # the tool's noise model
    real = np.asarray(measured[test_idx, lo:hi], dtype=np.float64)
    results = {"n_traces": args.n, "window": list(WIN), "profile_noise_std_mV": profile.noise_std * 1e3}

    # ---------------- 1. attack effort -----------------------------------------------------
    print("[1] CPA success rate vs number of traces...")
    guesses = np.arange(256, dtype=np.uint8)
    success = {"real": [], "synthetic": []}
    per_byte_needed = {"real": [], "synthetic": []}
    subsets = {n: [rng.choice(args.n, n, replace=False) for _ in range(REPS)] for n in TRACE_COUNTS}
    for name, data in (("real", real), ("synthetic", synth)):
        rates = np.zeros((16, len(TRACE_COUNTS)))
        for b in range(16):
            H = HW_LUT[SBOX[P[:, b][:, None] ^ guesses[None, :]]].astype(np.float64)
            s0 = MEASURED_SBOX_PEAKS[b] - lo
            T = data[:, s0 - CPA_HALF:s0 + CPA_HALF + 1]
            for j, n in enumerate(TRACE_COUNTS):
                rates[b, j] = np.mean(ranks_of_true_key(T, H, int(KEY[b]), subsets[n]) == 1)
        success[name] = rates.mean(0).tolist()
        per_byte_needed[name] = [next((TRACE_COUNTS[j] for j in range(len(TRACE_COUNTS)) if rates[b, j] >= 0.9), None)
                                 for b in range(16)]
    results["attack"] = {"trace_counts": TRACE_COUNTS, "repetitions": REPS, "mean_success_rate": success,
                         "traces_for_90pct_success_per_byte": per_byte_needed}

    # ---------------- 2. TVLA ------------------------------------------------------------------
    print("[2] Specific TVLA (HW(S-box) > 4 vs < 4)...")
    tvla = []
    t_curves = {}
    for b in range(16):
        g1, g0 = hw[:, b] > 4, hw[:, b] < 4
        tr, ts = welch_t(real[g1], real[g0]), welch_t(synth[g1], synth[g0])
        leak_r, leak_s = np.abs(tr) > 4.5, np.abs(ts) > 4.5
        tvla.append({"byte": b, "profile_corr": corr(tr, ts),
                     "max_abs_t_real": float(np.abs(tr).max()), "max_abs_t_synth": float(np.abs(ts).max()),
                     "peak_shift_samples": int(np.argmax(np.abs(ts)) - np.argmax(np.abs(tr))),
                     "leaky_samples_real": int(leak_r.sum()), "leaky_samples_synth": int(leak_s.sum()),
                     "leaky_set_jaccard": float((leak_r & leak_s).sum() / max((leak_r | leak_s).sum(), 1))})
        if b == 0:
            t_curves = {"real": tr, "synthetic": ts}
    results["tvla"] = tvla

    # ---------------- 3. SNR -------------------------------------------------------------------
    print("[3] SNR profiles...")
    snr_rows, snr_curves = [], {}
    for b in range(16):
        sr, ss = snr(real, hw[:, b]), snr(synth, hw[:, b])
        snr_rows.append({"byte": b, "profile_corr": corr(sr, ss), "peak_snr_real": float(sr.max()),
                         "peak_snr_synth": float(ss.max()),
                         "peak_shift_samples": int(np.argmax(ss) - np.argmax(sr))})
        if b == 0:
            snr_curves = {"real": sr, "synthetic": ss}
    results["snr"] = snr_rows

    # ---------------- 4. leave-one-column-out ----------------------------------------------------
    print("[4] Leave-one-column-out: refit without S-box column 3, predict it...")
    train_idx = np.sort(np.random.default_rng(11).choice(6000, 1000, replace=False))
    logs_tr = [pipe.run_trace_simulation(pts[i], n_instr)["execution_log"] for i in train_idx]
    mean_tr = np.zeros(T_full)
    for s in range(0, 6000, 1000):
        mean_tr += np.asarray(measured[s:s + 1000], dtype=np.float64).sum(0)
    mean_tr /= 6000
    mean_te = np.zeros(T_full)
    for s in range(6000, 10000, 1000):
        mean_te += np.asarray(measured[s:s + 1000], dtype=np.float64).sum(0)
    mean_te /= 4000
    fit_mask = np.zeros(T_full, bool); fit_mask[lo:LOCO_FIT_END] = True
    loco = InstructionTraceSynthesizer(T_full, ridge_alpha=1e-2).fit(
        logs_tr, np.asarray(measured[train_idx], dtype=np.float64), mean_tr,
        mean_fit_mask=fit_mask, data_fit_mask=fit_mask)
    e0, e1 = LOCO_EVAL
    n_eval = min(500, args.n)
    pm = loco.predict_mean()
    pdata = np.stack([loco.predict_data(l) for l in logs[:n_eval]])
    yr = np.asarray(measured[test_idx[:n_eval]], dtype=np.float64)

    def r2(p, y):
        return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))
    Pc = pdata[:, e0:e1] - pdata[:, e0:e1].mean(0)
    Rc = (yr - mean_tr)[:, e0:e1] - (yr - mean_tr)[:, e0:e1].mean(0)
    rho = (Pc * Rc).sum(0) / np.sqrt((Pc ** 2).sum(0) * (Rc ** 2).sum(0) + 1e-30)
    loco_synth = (pm[None, e0:e1] + pdata[:, e0:e1]
                  + rng.normal(0, np.median(loco.noise_std[lo:LOCO_FIT_END]), (n_eval, e1 - e0)))
    loco_ranks = {}
    for b in COL3:
        H = HW_LUT[SBOX[P[:n_eval, b][:, None] ^ guesses[None, :]]].astype(np.float64)
        loco_ranks[b] = int(ranks_of_true_key(loco_synth, H, int(KEY[b]), [np.arange(n_eval)])[0])
    # same region from the full-window model (the profile) for comparison
    full_clean = clean[:n_eval, e0 - lo:e1 - lo]
    results["leave_one_column_out"] = {
        "fit_samples": [lo, LOCO_FIT_END], "eval_samples": list(LOCO_EVAL), "n_eval_traces": n_eval,
        "mean_waveform_r2_unseen_column": r2(pm[e0:e1], mean_te[e0:e1]),
        "mean_waveform_r2_full_model_same_region": r2(full_clean.mean(0), mean_te[e0:e1]),
        "per_trace_r_unseen_column": float(np.mean([corr(pm[e0:e1] + pdata[i, e0:e1], yr[i, e0:e1]) for i in range(n_eval)])),
        "per_trace_r_full_model_same_region": float(np.mean([corr(full_clean[i], yr[i, e0:e1]) for i in range(n_eval)])),
        "data_rho_at_col3_peaks": {b: float(rho[MEASURED_SBOX_PEAKS[b] - e0]) for b in COL3},
        "cpa_rank_true_key_on_synthetic_col3": loco_ranks,
    }

    # ---------------- 5. noise ---------------------------------------------------------------------
    print("[5] Noise statistics...")
    resid = real - clean
    resid -= resid.mean(0)
    noise_synth = synth - clean

    def acf(x, lags):
        x = x - x.mean(1, keepdims=True)
        v = (x * x).mean()
        return [float((x[:, :-k] * x[:, k:]).mean() / v) for k in lags]
    lags = [1, 2, 3, 5, 10, 21]
    per_sample_std = resid.std(0)
    f = np.fft.rfftfreq(resid.shape[1])
    psd_r = (np.abs(np.fft.rfft(resid, axis=1)) ** 2).mean(0)
    psd_s = (np.abs(np.fft.rfft(noise_synth, axis=1)) ** 2).mean(0)
    low = f < 0.05
    results["noise"] = {
        "residual_std_real_mV": float(resid.std() * 1e3), "noise_std_synthetic_mV": float(noise_synth.std() * 1e3),
        "per_sample_std_real_min_max_mV": [float(per_sample_std.min() * 1e3), float(per_sample_std.max() * 1e3)],
        "autocorr_lags": lags, "autocorr_real": acf(resid, lags), "autocorr_synthetic": acf(noise_synth, lags),
        "power_fraction_below_0.05_cyc_per_sample_real": float(psd_r[low].sum() / psd_r.sum()),
        "power_fraction_below_0.05_cyc_per_sample_synth": float(psd_s[low].sum() / psd_s.sum()),
    }

    # ---------------- report -------------------------------------------------------------------
    a, tv, sn, lc, nz = (results["attack"], results["tvla"], results["snr"],
                         results["leave_one_column_out"], results["noise"])
    print("\n1. CPA success rate (mean over 16 bytes):")
    print("   traces   " + " ".join(f"{n:>5}" for n in TRACE_COUNTS))
    for k in ("real", "synthetic"):
        print(f"   {k:<9}" + " ".join(f"{v:>5.2f}" for v in a["mean_success_rate"][k]))
    print(f"2. TVLA: t-profile correlation median {np.median([r['profile_corr'] for r in tv]):.3f}; "
          f"max|t| real {np.mean([r['max_abs_t_real'] for r in tv]):.1f} vs synthetic {np.mean([r['max_abs_t_synth'] for r in tv]):.1f}; "
          f"leaky-set overlap (Jaccard) median {np.median([r['leaky_set_jaccard'] for r in tv]):.2f}; "
          f"max peak shift {max(abs(r['peak_shift_samples']) for r in tv)} samples")
    print(f"3. SNR: profile correlation median {np.median([r['profile_corr'] for r in sn]):.3f}; "
          f"peak SNR real {np.mean([r['peak_snr_real'] for r in sn]):.3f} vs synthetic {np.mean([r['peak_snr_synth'] for r in sn]):.3f}; "
          f"max peak shift {max(abs(r['peak_shift_samples']) for r in sn)} samples")
    print(f"4. Unseen column (bytes 3,7,11,15): mean-waveform R2 {lc['mean_waveform_r2_unseen_column']:.3f} "
          f"(full model {lc['mean_waveform_r2_full_model_same_region']:.3f}); per-trace r {lc['per_trace_r_unseen_column']:.3f} "
          f"(full {lc['per_trace_r_full_model_same_region']:.3f}); rho at peaks "
          f"{', '.join(f'{v:.2f}' for v in lc['data_rho_at_col3_peaks'].values())}; "
          f"CPA ranks on synthetic {list(lc['cpa_rank_true_key_on_synthetic_col3'].values())}")
    print(f"5. Noise: residual std real {nz['residual_std_real_mV']:.2f} mV vs model {nz['noise_std_synthetic_mV']:.2f} mV "
          f"(real per-sample range {nz['per_sample_std_real_min_max_mV'][0]:.2f}-{nz['per_sample_std_real_min_max_mV'][1]:.2f}); "
          f"autocorr lag1/2/5 real {nz['autocorr_real'][0]:.2f}/{nz['autocorr_real'][1]:.2f}/{nz['autocorr_real'][3]:.2f} "
          f"vs model {nz['autocorr_synthetic'][0]:.2f}/{nz['autocorr_synthetic'][1]:.2f}/{nz['autocorr_synthetic'][3]:.2f}; "
          f"low-freq power real {nz['power_fraction_below_0.05_cyc_per_sample_real']:.2f} vs model "
          f"{nz['power_fraction_below_0.05_cyc_per_sample_synth']:.2f}")

    with open(os.path.join(RESULTS_DIR, "sbox_equivalence.json"), "w") as fh:
        json.dump(results, fh, indent=2, default=str)

    x = np.arange(lo, hi)
    fig, ax = plt.subplots(2, 2, figsize=(14, 8.5))
    ax[0, 0].plot(TRACE_COUNTS, a["mean_success_rate"]["real"], "ko-", label="Real")
    ax[0, 0].plot(TRACE_COUNTS, a["mean_success_rate"]["synthetic"], "r^--", label="Synthetic")
    ax[0, 0].set_xscale("log"); ax[0, 0].set_xlabel("Number of traces"); ax[0, 0].set_ylabel("CPA success rate")
    ax[0, 0].set_title("1. Attack effort (mean over 16 key bytes)"); ax[0, 0].legend(); ax[0, 0].grid(alpha=.3)
    ax[0, 1].plot(x, t_curves["real"], "k", lw=.7, label="Real")
    ax[0, 1].plot(x, t_curves["synthetic"], "r", lw=.7, alpha=.8, label="Synthetic")
    ax[0, 1].axhline(4.5, ls=":", c="grey"); ax[0, 1].axhline(-4.5, ls=":", c="grey")
    ax[0, 1].set_title("2. Specific TVLA t-profile, byte 0"); ax[0, 1].legend(); ax[0, 1].grid(alpha=.3)
    ax[1, 0].plot(x, snr_curves["real"], "k", lw=.7, label="Real")
    ax[1, 0].plot(x, snr_curves["synthetic"], "r", lw=.7, alpha=.8, label="Synthetic")
    ax[1, 0].set_title("3. SNR profile, byte 0"); ax[1, 0].set_xlabel("Sample"); ax[1, 0].legend(); ax[1, 0].grid(alpha=.3)
    ax[1, 1].plot([0] + lags, [1] + nz["autocorr_real"], "ko-", label="Real residual noise")
    ax[1, 1].plot([0] + lags, [1] + nz["autocorr_synthetic"], "r^--", label="Model noise")
    ax[1, 1].set_title("5. Noise autocorrelation"); ax[1, 1].set_xlabel("Lag (samples)"); ax[1, 1].legend(); ax[1, 1].grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "sbox_equivalence.png"), dpi=170)
    plt.close()
    print(f"\nSaved results/sbox_equivalence.json and results/sbox_equivalence.png ({time.time() - t_start:.0f}s)")


if __name__ == "__main__":
    main()
