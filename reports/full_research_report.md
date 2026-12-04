# Instruction-Aware ARM Cortex-M0 Power Leakage Framework: Experimental Report

**Execution Timestamp:** 2026-11-17 22:23:14  
**Total Pipeline Runtime:** 0.0 seconds  

> **CORRECTION (2026-11-22) — read before using this report.**
> The Step-4 result and the "Core Contribution" claim below are **not supported**. Step 4 scored
> R^2 < 0 in every round, including the trained round 1 (r = 0.134), because a profile trained
> with warped timing was applied without the warp. With emulator timing and one uniform clock
> (16608 samples / 1063 cycles), the corrected full-trace model (scripts/timing/full_trace_model_v2.py)
> fitted on round 1 only predicts the unseen rounds 2-10 of overview_trace.npy at **r = 0.79,
> R^2 = 0.61**. Step 2 numbers use timing warped onto measured anchors (not predicted timing).
> Step 1 (build = gcc 7.2.1 -Os) stands; the clock is 15.6237 samples/cycle, not 15.584.
> Current status and numbers: docs/PROJECT_STATUS.md.

## 1. Executive Summary & Core Claim

> ~~**Core Contribution (withdrawn, see correction above):**~~ "Given the firmware binary, the tool generates the complete AES encryption trace for this Cortex-M0 setup. It was trained on one round and validated against measured traces of all ten rounds, plus a leave-one-region-out test on unseen code."

## 2. Experimental Results Summary

### Step 1: Firmware Build Identification from Power Landmarks
- **Identified Firmware Build:** `tiny_aes_m0_device.elf`
- **Timing Signature Error Score:** `0.0186`
- **Calibrated Clock Ratio:** `15.584` samples/cycle
- **Full-Timeline CPA Landmark RMSE:** `29.9` samples (vs 235.3 samples for GCC -O2)

### Step 2: Training on Whole Round with Pipeline Context (Held-Out N=500)
- **Full 15,000-Sample Window Shared R²:** 0.335 (Baseline) -> **0.477** (Pipeline Context, +0.142)
- **Full 15,000-Sample Window Per-Trace r:** 0.625 (Baseline) -> **0.736** (Pipeline Context, +0.110)
- **SubBytes Region (2150–6300):** R² = **0.843**, r = **0.904**
- **ShiftRows/MixColumns (6300–10500):** Turned from negative (-0.072) to positive (**+0.152**), r = **0.557**
- **CPA Key Recovery on Synthetic Traces:** **16/16** key bytes

### Step 3: Leave-One-Region-Out Validation on Unseen Code
- **Training Region (ARK + SB + SR):** R² = **0.519**, r = **0.754**
- **Unseen MixColumns Region:** R² = **-1.499**, r = **+0.005**, RMSE = **9.73 mV**

### Step 4: Full-Encryption Synthesis & Multi-Round Verification (overview_trace.npy)
- **Global 10-Round Full-Encryption Correlation:** r = **0.1845**
- **Mean Unseen Rounds Correlation (Rounds 2–10):** r = **0.1906**

| Round | Status | Sample Range | Correlation r | R² | RMSE (mV) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Round 1 | SEEN (Trained) | 7973–24581 | **0.1340** | -0.430 | 8.31 |
| Round 2 | UNSEEN | 24581–41189 | **0.1808** | -0.300 | 8.02 |
| Round 3 | UNSEEN | 41189–57797 | **0.1964** | -0.260 | 7.85 |
| Round 4 | UNSEEN | 57797–74405 | **0.1941** | -0.304 | 7.96 |
| Round 5 | UNSEEN | 74405–91013 | **0.1976** | -0.280 | 7.90 |
| Round 6 | UNSEEN | 91013–107621 | **0.1746** | -0.322 | 8.05 |
| Round 7 | UNSEEN | 107621–124229 | **0.1920** | -0.257 | 7.88 |
| Round 8 | UNSEEN | 124229–140837 | **0.2081** | -0.226 | 7.72 |
| Round 9 | UNSEEN | 140837–157445 | **0.2052** | -0.249 | 7.80 |
| Round 10 | UNSEEN (No MC) | 157445–170632 | **0.1667** | -0.426 | 8.56 |
