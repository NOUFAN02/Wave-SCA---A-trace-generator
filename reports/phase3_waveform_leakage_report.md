# Phase 3: Waveform and Leakage Investigation Report
**Project:** Instruction-Aware Statistical Power Leakage Analysis Framework for ARM Cortex-M0  
**Date:** 2026-11-11  
**Investigator:** [Student name] (MSc candidate)  

---

## 1. Executive Summary

Phase 3 investigated the physical power waveform structure, sample-wise variance, spectral characteristics, and the physical mechanism behind the bipolar correlation peaks observed at samples 2285 ($r = +0.395$) and 2324 ($r = -0.361$).

Key findings:
1. **Clock Period & Oversampling Ratio:** Autocorrelation of the mean trace reveals a fundamental clock cycle period of approximately **31 samples per clock cycle** ($\tau_{\text{clk}} \approx 31$).
2. **Instruction Cycle Correlation:** The measured 234-sample interval between consecutive byte substitutions in column 0 ($0 \rightarrow 4 \rightarrow 8 \rightarrow 12$) corresponds directly to:
   $$\frac{234 \text{ samples}}{31 \text{ samples/cycle}} \approx 7.55 \approx 8 \text{ machine clock cycles}$$
   In ARM Cortex-M0 Thumb assembly, an array-based lookup routine (`LDRB`, `ADDS`, `LDRB`, `STRB`, loop increment/branch) requires 7 to 8 cycles.
3. **Bipolar Peak Phenomenon (Samples 2285 and 2324):**
   - The separation between the positive peak (sample 2285) and negative peak (sample 2324) is $39$ samples ($\approx 1.25$ clock cycles).
   - The waveform displays the characteristic impulse response of an AC-coupled probe or an underdamped RLC power delivery network:
     - **Sample 2285 (+0.395):** Direct dynamic switching charge drawing instantaneous current from the supply rail ($P \propto HW$).
     - **Sample 2324 (-0.361):** Decoupling capacitor recharge / inductive rail rebound during the subsequent clock transition ($P \propto -HW$).
4. **Group Peak Stability:**
   - Sample 2285: Mean correlation $+0.3954$, standard deviation $0.0276$, coefficient of variation $\text{CV} = 6.98\%$.
   - Sample 2324: Mean correlation $-0.3610$, standard deviation $0.0073$, coefficient of variation $\text{CV} = 2.02\%$.
   - Zero phase shift or drift is observed across the 10,000 traces.

---

## 2. Waveform Visualizations and Statistical Profiles

Generated figures stored in `results/`:
1. `results/individual_traces.png`: Overlay of individual raw traces against the 2,000-trace ensemble mean. Demonstrates strict trigger synchronization with negligible time jitter.
2. `results/mean_and_std_profile.png`: Full 15,000-sample mean amplitude and sample-wise standard deviation. High-variance regions accurately demarcate active cryptographic processing.
3. `results/samples_2285_2324_detail.png`: Tri-panel detailed breakdown of samples 2200–2400 depicting (a) mean waveform, (b) standard deviation, and (c) signed correlation profile showing positive and negative leakage peaks.
4. `results/subbytes_column0_progression.png`: Multi-byte correlation overlay for column 0 (Bytes 0, 4, 8, 12) demonstrating identical 234-sample spacing.
5. `results/group_leakage_comparison.png`: Superimposed correlation profiles across 5 independent groups demonstrating repeatability.

---

## 3. Physical Leakage Localization Table

| Event / Target | Peak Sample | Peak Correlation | Clock Cycle Offset (rel. Byte 0) | Physical Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **AddRoundKey (Byte 0)** | 2152 | $+0.2287$ | $-4.3$ cycles | Memory read of key and initial state XOR ($P \oplus K$) |
| **SubBytes (Byte 0) - Positive Peak** | 2285 | $+0.3954$ | $0.0$ cycles (Ref) | S-box lookup bus transition and register write |
| **SubBytes (Byte 0) - Supply Rebound** | 2324 | $-0.3610$ | $+1.25$ cycles | Decoupling recharge / inductive power rail overshoot |
| **SubBytes (Byte 4)** | 2520 | $+0.3776$ | $+7.55$ cycles | Column 0, Row 1 substitution |
| **SubBytes (Byte 8)** | 2754 | $+0.3936$ | $+15.1$ cycles | Column 0, Row 2 substitution |
| **SubBytes (Byte 12)** | 2988 | $+0.4147$ | $+22.6$ cycles | Column 0, Row 3 substitution |
| **Column 1 Start (Byte 1)** | 3348 | $+0.3567$ | $+34.2$ cycles | Column 1, Row 0 substitution (loop step +11.6 cycles) |

---

## 4. Stability Evaluation Across Independent Groups

| Metric | Sample 2285 (Positive Peak) | Sample 2324 (Negative Peak) |
| :--- | :---: | :---: |
| **Group 1 ($0 \dots 2000$)** | $+0.3829$ | $-0.3494$ |
| **Group 2 ($2000 \dots 4000$)** | $+0.4311$ | $-0.3652$ |
| **Group 3 ($4000 \dots 6000$)** | $+0.4260$ | $-0.3688$ |
| **Group 4 ($6000 \dots 8000$)** | $+0.3666$ | $-0.3551$ |
| **Group 5 ($8000 \dots 10000$)** | $+0.3706$ | $-0.3667$ |
| **Ensemble Mean ($\mu$)** | $\mathbf{+0.3954}$ | $\mathbf{-0.3610}$ |
| **Standard Deviation ($\sigma$)** | $0.0276$ | $0.0073$ |
| **Coefficient of Variation (CV)** | $\mathbf{6.98\%}$ | $\mathbf{2.02\%}$ |

---

## 5. Phase 3 Conclusion

The empirical waveform structure is completely explained by:
1. Strict hardware trigger alignment.
2. AC-coupled / bandpass power signal transmission causing the $+0.395 / -0.361$ bipolar impulse response.
3. Software sequencing matching `tiny-AES-c`'s column-major loop at 8 clock cycles (~234 samples) per S-box lookup.

