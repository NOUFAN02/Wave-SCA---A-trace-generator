# Phase 5: Leakage Prediction Framework Report
**Project:** Instruction-Aware Statistical Power Leakage Analysis Framework for ARM Cortex-M0  
**Date:** 2026-11-11  
**Investigator:** [Student name] (MSc candidate)  

---

## 1. Executive Summary

Phase 5 developed and integrated an end-to-end modular research framework for predicting, modeling, and evaluating data-dependent side-channel leakage in ARM Cortex-M0 microcontrollers.

The framework consists of seven interconnected components (A through G):
- **Component A (Firmware Input Module):** Dissects firmware assembly and C sources (`tiny-AES-c`), detecting algorithm characteristics and S-box lookup tables.
- **Component B (Execution Analysis Module):** Cycle-accurate Cortex-M0 emulator capturing instruction execution sequences, register transitions, and bus activity.
- **Component C (Leakage Model Engine):** Parametric statistical model combining instruction baselines, memory data/address transitions, and non-linear interactions.
- **Component D (Predicted Leakage Generator):** Produces both discrete event-level sequences and continuous physical-like waveforms via RLC bipolar impulse response convolution.
- **Component E (Measured Trace Analysis Module):** Memory-efficient chunked loading, alignment verification, and statistical profiling.
- **Component F (Evaluation Engine):** Full statistical metrics suite (Pearson correlation, MAE, RMSE, $R^2$, and $p$-values).
- **Component G (Reporting Module):** Automated generation of CSV instruction logs, JSON summaries, and publication-grade plots.

---

## 2. Technical Architecture Specification

```
+-----------------------------------------------------------------------------------------+
|                               FIRMWARE & DATASET INPUT                                  |
|   - Plaintext Blocks (10k)          - Measured Traces (trace_set_10k.npy)               |
|   - tiny-AES-c / Assembly Code      - Candidate Keys                                    |
+-----------------------------------------------------------------------------------------+
                                           |
                                           v
+-------------------------------------+         +-----------------------------------------+
| [A] Firmware Input Module           |         | [E] Measured Trace Analysis Module      |
|  - Cryptographic routine detection  |         |  - Memory-mapped chunk loading          |
|  - S-box & AddRoundKey validation   |         |  - Trigger alignment check              |
+-------------------------------------+         |  - Sample-wise mean & variance profile  |
                   |                            +-----------------------------------------+
                   v                                                 |
+-------------------------------------+                              |
| [B] Execution Analysis Module       |                              |
|  - ARMv6-M Thumb Emulator (Unicorn) |                              |
|  - Register & bus transition logs   |                              |
|  - Cycle-latency tracking (TRM)     |                              |
+-------------------------------------+                              |
                   |                                                 |
                   v                                                 |
+-------------------------------------+                              |
| [C] Leakage Model Engine            |                              |
|  - Parametric instruction weights   |                              |
|  - Register HD, Data HW, Addr HD    |                              |
|  - Non-linear interaction terms     |                              |
+-------------------------------------+                              |
                   |                                                 |
                   v                                                 |
+-------------------------------------+                              |
| [D] Predicted Leakage Generator     |                              |
|  - Discrete event-level leakage     |                              |
|  - Continuous waveform synthesis    |                              |
|    (Bipolar RLC impulse convolution)|                              |
+-------------------------------------+                              |
                   \                                                /
                    \                                              /
                     v                                            v
+-----------------------------------------------------------------------------------------+
| [F] Evaluation Engine                                                                   |
|  - Pearson correlation comparison      - Error metrics (RMSE, MAE, R^2)                 |
|  - Fixed-sample & windowed CPA         - Statistical significance & null permutation    |
+-----------------------------------------------------------------------------------------+
                                           |
                                           v
+-----------------------------------------------------------------------------------------+
| [G] Reporting Module                                                                    |
|  - Publication plots (PNG)             - CSV instruction event traces                   |
|  - JSON summaries                      - Comprehensive research report                  |
+-----------------------------------------------------------------------------------------+
```

---

## 3. Integration Validation Results

1. **Firmware Dissection:** Identified `tiny-AES-c` implementation, 19 functions, and 256-entry S-box table.
2. **Execution Emulation:** AddRoundKey and SubBytes traced across 113 instructions and 209 cycles.
3. **Discrete Event Predictions:** Generated 113 predicted leakage values (mean $15.35$, max $29.75$).
4. **Continuous Waveform Synthesis:** Synthesized 15,000-sample power waveform matching the bipolar impulse response of physical AC-coupled measurements.
5. **Artifacts Exported:**
   - Instruction trace CSV: `results/instruction_execution_trace.csv`
   - Comparison plot: `results/predicted_vs_measured_waveform.png`
   - Integration JSON: `results/phase5_framework_summary.json`

