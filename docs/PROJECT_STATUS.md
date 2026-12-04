# Project status — current pipeline, results and superseded material

_Last updated: 2026-11-25._ This file is the single reference for what is current. When
another report or script disagrees with it, this file wins.

## 1. Data

| File | Content | Used for |
|---|---|---|
| `data/trace_set_10k.npy` | 10,000 measured traces × 15,000 samples, **round 0 + round 1 only** (≈ 9% of the encryption) | key recovery, fitting, all per-trace tests |
| `data/plaintext_new.txt` | the 10,000 plaintexts (fixed key `CAFEBABE DEADBEAF CAFEBABE DEADBEAF`) | CPA, emulation |
| `data/overview_trace.npy` | one full-length capture (181,831 samples, all 10 rounds); r = 0.9955 with the dataset mean, i.e. effectively an average | waveform validation of rounds 2–10 (contains no usable key leakage) |

The dataset window starts at overview sample 10,000.

## 2. Current pipeline

| Step | What | Script / module |
|---|---|---|
| Key recovery | first-round CPA, HW(SBox(P⊕K)), all 16 bytes recovered | `scripts/run_phase2_cpa.py`, `scripts/test_all_bytes.py` |
| Build identification | device firmware = tiny-AES-c, **arm-none-eabi-gcc 7.2.1 -Os** (`target_firmware/build/tiny_aes_m0_device.elf`); clock-independent timing ratios match within 0.2% | `scripts/build_id/timing_signature.py`, `scripts/build_id/build_matrix.py` |
| Timing | emulator cycles, **one uniform clock**: 16,608 samples per round / 1,063 cycles = **15.6237 samples/cycle**; all nine measured round gaps are 16,608 ± 1 | `framework/waveform/full_trace_simulator.py` |
| Shared waveform | per-mnemonic pulse shapes + previous-instruction context + clock pulse, smooth basis, fitted on the round-1 mean trace | `scripts/timing/full_trace_model_v2.py` |
| Key leakage | per-mnemonic pulse shapes for register HD, HW of written value, memory data HW/HD, address HD; fitted on 1,500 single traces | `framework/waveform/data_leakage_model.py`, `scripts/simulator/build_and_test_leakage_v2.py` |
| Noise | Gaussian, coloured like the measured residual spectrum | `framework/waveform/full_trace_simulator.py` |

Splits: traces 0–5999 training pool (1,500 used), **6000–6999 held-out test**, 7000–9999 unused.
Rounds 2–10 of the overview trace are never used for fitting or model selection.

## 3. Results

### 3.1 Waveform (shape and timing), against the measured overview trace
Fitted on round 1 only:

| | r | R² |
|---|---|---|
| Rounds 2–9 (unseen) | ≈ 0.80 | ≈ 0.62 |
| Round 10 (unseen, no MixColumns) | 0.73 | 0.53 |
| Whole encryption | 0.79 | 0.61 |

Previous attempt for comparison (17 Nov report, warp-trained profile without warp): r = 0.18, R² < 0 in every round.

### 3.2 Key leakage, round 1, 1,000 held-out traces (real vs synthetic of the same plaintexts)
Mean over the 16 bytes of the CPA peak |r| with HW of the intermediate:

| Intermediate | Real | Synthetic | Median peak offset |
|---|---|---|---|
| ARK0 = P ⊕ K | 0.343 | 0.299 | 8 samples |
| SB = SBox(P ⊕ K) | 0.408 | 0.393 | 1 sample |
| MC = MixColumns output | 0.417 | 0.413 | 8 samples |
| ARK1 = MC ⊕ K1 | 0.177 | 0.178 | (weak leak, near noise level) |

With 1,000 traces the noise floor of a CPA peak is |r| ≈ 0.12. CPA on 1,000 synthetic traces recovers the full key.
**Leave-MixColumns-out** (leakage kernels refitted with dataset samples 7524–14886 — all round-1
MixColumns code — excluded): MixColumns leakage is still predicted at **0.382** (real 0.417, median
peak offset 7 samples); SubBytes is unaffected (0.388). The leak of code the leakage model never saw
is predicted from instruction-level kernels learned on other code.

Caveat: the CPA-curve similarity (correlation of the whole real and synthetic CPA curves) is only
0.19–0.43: the main peaks match, smaller secondary peaks (e.g. where ShiftRows/MixColumns reload the
S-box outputs) are partly missing.

Model: `profiles/data_leakage_v2.npz`; full results per byte: `results/simulator/leakage_v2.json`.

### 3.3 Baseline comparison (same firmware, timing, training/test traces and metrics)

| Metric | ELMO published coeffs | ABBY/ELMO-style refit | **Ours** | Real |
|---|---|---|---|---|
| Rounds 2–10 waveform R² (unseen) | 0.151 | 0.417 | **0.611** | — |
| Rounds 2–10 waveform r | 0.392 | 0.713 | **0.791** | — |
| Round-1 held-out R² (mean trace) | 0.134 | 0.415 | **0.518** | — |
| Trace-to-trace variance explained | 0.7% | 2.9% | **3.6%** | — |
| ARK0 CPA peak \|r\| | 0.140 | 0.267 | **0.299** | 0.343 |
| SB CPA peak \|r\| (median peak offset) | 0.166 (2210) | 0.380 (20) | **0.393 (1)** | 0.408 |
| MC CPA peak \|r\| | 0.139 | 0.404 | **0.413** | 0.417 |
| ARK1 CPA peak \|r\| | 0.129 | 0.176 | 0.178 | 0.177 |
| Leave-MC-out: MC CPA peak \|r\| | 0.151 | **0.409** | 0.382 | 0.417 |

- **ELMO published**: coefficients unchanged (fitted by the ELMO authors on their own STM32F0 board);
  only a generic pulse and scale fitted here. Its leakage peaks do not reach the noise floor at the right
  places (≈ 0.12–0.17), consistent with leakage models not transferring between boards/setups.
  957 of 6,220 executed instructions (branches, push/pop, uxtb, bl/bx) are not profiled by ELMO.
- **ABBY/ELMO-style refit** (`scripts/baseline/cycle_level_baseline.py`): same features as ours, but one
  value per instruction and one generic learned pulse (separately for waveform and leakage).
- **Findings.** (1) Per-instruction pulse shapes give a large gain for the waveform (R² 0.42 → 0.61 on
  unseen rounds). (2) For key leakage the gain is small: the simple one-value-per-instruction model
  already reaches most of the CPA peak heights; ours is closer in every round-1 operation and places
  the SubBytes peak exactly (1 vs 20 samples). (3) On code excluded from training (leave-MC-out) the
  simpler baseline generalises slightly better (0.409 vs 0.382): with fewer parameters it overfits less.

Results: `results/baseline/elmo_published.json`, `results/baseline/cycle_level_baseline.json`.

### 3.4 Ablation (what each ingredient contributes)

**Waveform** (`scripts/ablation/waveform_ablation.py`; same protocol for every row: round-1
held-out blocks, then unseen rounds 2–10 of the overview trace):

| Row | Model | Round-1 held-out R² | Rounds 2–10 r | Rounds 2–10 R² |
|---|---|---|---|---|
| A | wrong build (gcc 12 -O2), final model settings | −0.252 | 0.213 | 0.037 |
| B0 | correct build, instruction-**class** pulses, short | 0.248 | 0.458 | 0.208 |
| B | correct build, per-**mnemonic** pulses, short | 0.233 | 0.464 | 0.213 |
| C | + long smooth pulses (150 samples) | 0.395 | 0.627 | 0.384 |
| **D** | **+ pipeline context = final model** | **0.518** | **0.791** | **0.611** |
| E | final model + CPA-landmark stall corrections | 0.410 | 0.569 | 0.322 |
| R | one value per instruction + one generic pulse (ABBY/ELMO-style) | 0.415 | 0.713 | 0.417 |

Reading: the correct firmware build is a precondition (A); long pulses (B→C) and pipeline context
(C→D) each add about 0.2 R². Per-mnemonic vs per-class pulses alone makes no difference (B0 vs B).
Without context, per-instruction pulses (C, 0.384) do not beat the one-value baseline (R, 0.417, which
includes previous/next-instruction terms); the gain over the baseline comes from combining
per-instruction pulse shapes with pipeline context. Landmark-fitted stall corrections hurt (D→E).

**Key leakage** (round 1, 1,000 held-out traces, mean CPA peak |r| over 16 bytes):

| Model | ARK0 | SB | MC | ARK1 | Leave-MC-out MC | Variance explained |
|---|---|---|---|---|---|---|
| per-class kernels, coarse (v1) | 0.136 | 0.335 | 0.164 | 0.128 | 0.150 | 1.0% |
| per-mnemonic + HW(written value), kernels from −10 samples | 0.155 | 0.374 | 0.218 | 0.136 | 0.273 | 1.6% |
| **+ kernels from −90 samples (final)** | **0.299** | **0.393** | **0.413** | **0.178** | **0.382** | **3.6%** |
| one value per instruction + generic pulse (baseline) | 0.267 | 0.380 | 0.404 | 0.176 | 0.409 | 2.9% |
| real | 0.343 | 0.408 | 0.417 | 0.177 | 0.417 | — |

Reading: allowing leakage to start before the emulated instruction (timeline offset, below) is the
decisive change for ARK0 and MC.

The −90-sample kernels mean that, relative to the anchor used (first S-box lookup at dataset sample 2286),
the measured leaks occur ≈ 62 samples (4 cycles) earlier than the emulated instructions that carry
them. The consistent explanation: **the measured peak at 2286 is the store of the S-box output**,
not the lookup, and the whole instruction timeline sits ≈ 4 cycles earlier than anchored. The
wide kernels absorb this; re-anchoring the timeline would be the cleaner fix (open item).

## 4. Limitations (state these in the thesis)
1. One device, one measurement setup, one firmware (tiny-AES-c), one key.
2. Key leakage can only be measured in round 1; for rounds 2–10 it is predicted by the same model
   (same instructions) but cannot be validated: no per-trace data exist for those rounds.
3. Rounds 2–10 validate the average waveform only (the overview trace is effectively an average).
4. About 38% of the waveform variance in rounds 2–10 is not explained; tall peaks are under-predicted.
5. Generalisation to other firmware is untested; pulse shapes exist only for instructions that occur in AES.

## 5. Superseded material (kept for reproducibility; do not report without the notes)

| Item | Problem | Use instead |
|---|---|---|
| `profiles/cortex_m0_setup.npz`, `scripts/build_device_profile.py`, `scripts/synthesize_firmware.py`, `scripts/validate_synthesis_tool.py`, `scripts/validate_firmware_timing.py`, phase-5 framework | built on the gcc 12 -O2 rebuild at 21.25 samples/cycle, SubBytes window only | current pipeline above |
| `reports/full_research_report.md`, `scripts/step4_full_encryption_synthesis.py`, `scripts/run_research_pipeline.py`, `results/step4_overview_validation.json`, `results/consolidated_research_metrics.json` | Step-4 claim (r = 0.18, "validated across ten rounds") is wrong | §3.1 |
| `scripts/step2_train_full_round_pipeline.py`, `profiles/cortex_m0_full_round.npz` | timing warped onto measured anchors, so not a timing prediction | `scripts/timing/full_trace_model_v2.py` |
| `scripts/full_trace_match.py`, `scripts/full_trace_warp.py` | early full-window tests (short kernels / warp) | §3.1 |
| `scripts/timing/calibrate_timing.py`, `scripts/timing/integer_timing_search.py` | stall-correction attempts; kept as a documented negative result | uniform clock |
| `scripts/profiled_attack.py` | valid for the -O2-era profile; re-run with the current simulator before reporting | — |
| Spc 15.584 (CPA-landmark fit) | biased by leak latencies | 15.6237 (round period) |
| "CPA peak at 2286 = S-box lookup" (earlier explanation) | evidence indicates the store of the S-box output | §3.3 |
