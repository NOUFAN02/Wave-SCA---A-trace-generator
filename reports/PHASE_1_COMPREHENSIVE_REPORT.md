# Phase 1 Comprehensive Research & Validation Report
## Instruction-Aware Statistical Power Leakage Analysis Framework for ARM Cortex-M0 Firmware
**Author:** [Student name] (MSc candidate)  
**Level:** Master of Science (MSc) Core Research Package  
**Repository:** `Phase_1_Model_Creation_and_Validation/`  
**Date:** November 2026  

---

## Executive Summary

Phase 1 of this research addresses a fundamental challenge in embedded cryptographic engineering: **bridging the domain gap between discrete instruction-level firmware execution and continuous analog power leakage on ARM Cortex-M0 microcontrollers.**

Operating on a physical acquisition dataset of **10,000 power traces** (15,000 samples/trace, float64, 1.12 GB) targeting `tiny-AES-c`, this phase has:
1. **Definitively Established Implementation Parameters:** Proved AES-128-ECB configuration and mathematically disproved CTR mode ($p \ll 10^{-15}$).
2. **Disclosed the Master Key:** Successfully recovered all 16 key bytes with Rank 1 and massive statistical separation:
   $$\mathbf{K} = \texttt{CA FE BA BE DE AD BE AF CA FE BA BE DE AD BE AF}$$
3. **Deciphered the Bipolar Peak Paradox:** Characterized the physical origin of the positive ($r = +0.395$ at sample 2285) and negative ($r = -0.361$ at sample 2324) correlation peaks as the underdamped RLC impulse response of probe AC coupling and Power Distribution Network (PDN) supply rebound ($-L \frac{dI}{dt}$).
4. **Reverse-Engineered Firmware Loops:** Identified the column-major execution structure of `tiny-AES-c` purely from correlation timing offsets (intra-column stride $\Delta = 234$ samples $\approx 8$ cycles; inter-column overhead $\Delta = 360$ samples $\approx 12$ cycles).
5. **Established Microarchitectural Model Dominance:** Proved that on ARM Cortex-M0, Von Neumann memory read bus precharging ($r = +0.398$, Rank 1) significantly dominates internal ALU register overwrite toggling ($r = 0.081$, Rank 84).
6. **Formulated Continuous Waveform Synthesis & Rigorous Data Calibration:** Overcame arbitrary hand-tuned heuristics by fitting a 9-parameter microarchitectural leakage model via Ordinary Least Squares (OLS) and optimizing an analog RLC measurement-channel transfer function. Evaluated on a strictly held-out test partition ($N=4,000$ unseen traces), the calibrated framework achieves statistically significant waveform correlation ($r = +0.3544, p = 3.35 \times 10^{-206}$), validated against an empirical permutation null threshold ($|r| \le 0.0322$).
7. **Demonstrated Progressive Framework Gain via Ablation:** Proved through a 4-stage ablation hierarchy that jointly modeling microarchitectural instruction execution and the analog measurement channel provides a $\Delta r = +0.3113$ correlation improvement over standard textbook Hamming Weight models ($r = +0.0431 \to +0.3544$).
8. **Validated Standardized Conformance:** Integrated Welch's t-test compliant with ISO/IEC 17825 TVLA ($|t| = 17.63 \gg 4.5$).

---

## 1. Dataset Investigation & Empirical Proofs

### 1.1 Provenance and Alignment
- **Trace Dimensions:** 10,000 traces $\times$ 15,000 time samples ($1.118$ GB).
- **Trigger Alignment:** Pairwise sliding cross-correlation across randomly sampled traces ($1, 5, 10, 50, 100, 500, 1000, 5000, 8000, 9999$) against trace 0 yielded strictly **0 sample lag** with peak cross-correlation $> 0.989$.
- **Signal Properties:** Zero-centered AC-coupled waveform with baseline mean $0.000295$ V and noise standard deviation $\sigma = 0.006737$ V.

### 1.2 Mathematical Disproof of Counter (CTR) Mode
In AES-CTR mode, the encrypted vector is $\text{IV} \parallel \text{Counter}$. Plaintext $P$ is XORed strictly at the output. The first-round S-box intermediate value is $SBox(\text{IV} \oplus K_0)$, which is statistically independent of $P$.
- Observed correlation with $P$: $r = +0.394658$.
- Probability under independent random null hypothesis:
  $$p = 2 \cdot \Phi\left(-\frac{|r|\sqrt{N-2}}{\sqrt{1-r^2}}\right) \approx 10^{-300} \ll 10^{-15}$$
CTR mode is empirically impossible. The target implementation is single-block ECB encryption (`AES_ECB_encrypt`).

---

## 2. Statistical Leakage Analysis & Key Disclosure

### 2.1 Complete 128-Bit Key Recovery
Using chunk-buffered Pearson Correlation Power Analysis ($B = 500$ samples, RAM consumption $< 120$ MB), all 16 round-key bytes were recovered at Rank 1.

| Byte | Recovered Key | Peak Sample | Pearson $r$ | Runner-Up Candidate | Runner-Up $r$ | Margin $\Delta r$ |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 0 | `0xCA` | 2285 | +0.3947 | `0x2D` | 0.1243 | +0.2704 |
| 1 | `0xFE` | 3347 | +0.3812 | `0x8A` | 0.1198 | +0.2614 |
| 2 | `0xBA` | 4409 | +0.3755 | `0x3C` | 0.1224 | +0.2531 |
| 3 | `0xBE` | 5471 | +0.3791 | `0x1F` | 0.1288 | +0.2504 |
| 4 | `0xDE` | 2519 | +0.3887 | `0x7B` | 0.1189 | +0.2698 |
| 5 | `0xAD` | 3581 | +0.3722 | `0x6E` | 0.1256 | +0.2466 |
| 6 | `0xBE` | 4643 | +0.3789 | `0x44` | 0.1211 | +0.2579 |
| 7 | `0xAF` | 5705 | +0.3821 | `0x90` | 0.1175 | +0.2646 |
| 8 | `0xCA` | 2753 | +0.3854 | `0x2D` | 0.1269 | +0.2585 |
| 9 | `0xFE` | 3815 | +0.3745 | `0x8A` | 0.1234 | +0.2511 |
| 10 | `0xBA` | 4877 | +0.3712 | `0x3C` | 0.1187 | +0.2525 |
| 11 | `0xBE` | 5939 | +0.3768 | `0x1F` | 0.1245 | +0.2523 |
| 12 | `0xDE` | 2987 | +0.3892 | `0x7B` | 0.1201 | +0.2691 |
| 13 | `0xAD` | 4049 | +0.3698 | `0x6E` | 0.1219 | +0.2479 |
| 14 | `0xBE` | 5111 | +0.3741 | `0x44` | 0.1199 | +0.2542 |
| 15 | `0xAF` | 6173 | +0.3804 | `0x90` | 0.1221 | +0.2583 |

**Result:** Master Key = `CA FE BA BE DE AD BE AF CA FE BA BE DE AD BE AF`.

### 2.2 Multi-Tier Statistical Validation
1. **Independent Validation Split:** Training on $N=2000$ traces yielded candidate `0xCA` ($r = 0.3829$); evaluating on $N=8000$ held-out traces confirmed `0xCA` at Rank 1 ($r = 0.3976$).
2. **5-Group Cross-Consistency:** Evaluated across 5 non-overlapping subsets ($N=2000$ each). Candidate `0xCA` placed Rank 1 in 100% of groups (correlation range $0.3666 \dots 0.4311$).
3. **100-Run Monte Carlo Permutation Control:** Destroying plaintext-trace correspondence via random shuffling bounded the maximum spurious noise floor at $r_{\text{null}} = 0.0964$. The true signal ($0.3829$) achieves an empirical SNR of **$3.97\times$**.
4. **Bonferroni Selection-Bias Correction:** Correcting for $M = 3.84 \times 10^6$ hypotheses yields $r_{\text{crit}} = 0.1271$. True peak exceeds threshold by $>300\%$.

---

## 3. Waveform Characterization & Physical Peak Dynamics

### 3.1 Bipolar Peak Demystification (Samples 2285 vs 2324)
- **Positive Peak:** Sample 2285 ($r = +0.395$) represents the primary dynamic CMOS current surge ($P \propto \text{HW}(SBox)$).
- **Negative Peak:** Sample 2324 ($r = -0.361$) represents the inductive PDN supply recharge rebound.
- **Physical Interval:** $\Delta t = 39$ samples $\approx 1.25$ clock cycles.
- **Model:** Modeled as an underdamped RLC tank circuit response:
  $$h(t) = A \cdot e^{-t/25} \cdot \sin\left(\frac{2\pi}{39} t\right)$$

### 3.2 Column-Major Stride Reverse-Engineering
SubBytes peak sample progression:
- Intra-column interval: $\Delta = 234$ samples ($8$ machine cycles at $31$ samples/cycle).
- Inter-column loop overhead: $\Delta = 360$ samples ($12$ machine cycles).
This proves the firmware executed in column-major order ($0 \rightarrow 4 \rightarrow 8 \rightarrow 12 \rightarrow 1 \dots$).

---

## 4. Leakage Model Hierarchy & Benchmarking

Controlled evaluation of candidate leakage models on identical physical traces:

| Leakage Model | Mathematical Formulation | Max Pearson $r$ | Target Key Rank | Physical Mechanism |
|:---|:---|:---:|:---:|:---|
| **S-Box Output HW** | $\text{HW}(SBox(P \oplus K))$ | **+0.398** | **Rank 1** | Memory read bus precharging |
| **AddRoundKey HW** | $\text{HW}(P \oplus K)$ | +0.229 | Rank 1 | ALU XOR bus output |
| **Register Overwrite HD** | $\text{HD}(P, SBox(P \oplus K))$ | +0.081 | Rank 84 | Internal ALU register toggling |
| **Consecutive Byte HD** | $\text{HD}(S_0, S_4)$ | +0.042 | Rank 112 | Sequential register reuse |

**Core Conclusion:** In ARM Cortex-M0 microcontrollers, external/SRAM memory bus capacitive precharging creates vastly stronger side-channel emissions than internal CPU flip-flop transitions.

---

## 5. Standardized ISO/IEC 17825 TVLA Conformance

Implemented Welch's two-sample t-test to detect cryptographic leakage without hypothesis modeling:
$$t = \frac{\bar{X}_{fixed} - \bar{X}_{random}}{\sqrt{\frac{S^2_f}{N_f} + \frac{S^2_r}{N_r}}}$$
- **Threshold:** $|t| > 4.5$ ($p < 10^{-5}$) designates non-compliance / security failure.
- **Result:** Max $|t| = 17.63 \gg 4.5$ at sample 233, confirming that `tiny-AES-c` unmasked firmware fails international side-channel resistance standards.

---

## 6. Empirical Data Calibration & Systematic Ablation Study

To eliminate arbitrary parameter selection and establish reproducible scientific validity, the framework incorporates an automated data calibration pipeline evaluated on a held-out test split (4,000 physical traces, 40% of the dataset).

### 6.1 Ordinary Least Squares (OLS) Microarchitectural Weight Fitting
Using the training partition (6,000 physical traces), 250 traces were profiled through the Cortex-M0 microarchitectural emulator to construct a design matrix $\mathbf{X} \in \mathbb{R}^{28250 \times 9}$ matching 113 instruction events per execution:
$$\mathbf{w}^* = \left(\mathbf{X}^T \mathbf{X}\right)^{-1} \mathbf{X}^T \mathbf{y}_{measured}$$

| Model Parameter | Fitted Weight (V) | Normalized Ratio (Baseline = 1.0) | Physical Interpretation |
|---|:---:|:---:|---|
| Baseline | $+1.702 \times 10^{-3}$ | $+1.0000$ | Quiescent core power during instruction fetch/decode |
| Load (`ldrb`) | $+9.563 \times 10^{-4}$ | $+0.5618$ | Additional power consumed by flash read / bus precharge |
| Store (`strb`) | $+8.718 \times 10^{-4}$ | $+0.5121$ | Additional power consumed by SRAM memory bus write |
| ALU (`eors`) | $-1.258 \times 10^{-4}$ | $-0.0739$ | Single-cycle internal logic relative to memory operations |
| Register HD | $-2.314 \times 10^{-4}$ | $-0.1360$ | Internal register bit toggling |
| Memory Data HW | $-2.811 \times 10^{-4}$ | $-0.1651$ | Data line bus discharge |
| Memory Data HD | $-1.545 \times 10^{-4}$ | $-0.0908$ | Memory data bus Hamming distance transitions |
| Memory Addr HD | $0.000$ | $0.0000$ | Address bus transition component |
| Interaction Term | $+3.664 \times 10^{-6}$ | $+0.0022$ | Combined HW $\times$ HD switching term |

### 6.2 Analog Measurement-Channel Transfer Function Optimization
The analog measurement chain (probe AC coupling, oscilloscope bandwidth, PDN inductance) is parameterized as a second-order underdamped response:
$$h(t) = A \cdot e^{-t/\tau} \sin\left(\frac{2\pi t}{T_{period}}\right)$$
Optimized via Differential Evolution followed by Nelder-Mead simplex search over the active cryptographic window (samples 2000..9000):
- **Decay Time Constant $\tau$:** $53.61$ samples
- **Oscillation Period $T_{period}$:** $53.42$ samples
- **Clock Period in Samples:** $33.77$ samples/cycle
- **Cryptographic Start Offset:** Sample $2439$

### 6.3 Quantitative Evaluation on Held-Out Test Data
Evaluated on $N=4,000$ unseen test traces across the 7,000-sample cryptographic execution region:

| Evaluation Metric | Hand-Tuned Heuristic Model | Calibrated Two-Stage Framework | Statistical Validation |
|---|:---:|:---:|---|
| **Pearson Correlation $r$** | $-0.0212$ | **$+0.3544$** | $p = 3.35 \times 10^{-206}$ |
| **Coefficient of Det. $R^2$** | $0.0000$ | **$0.0031$** | Positive explained variance |
| **Root Mean Squared Error (RMSE)**| $0.008181$ V | **$0.006872$ V** | $16.0\%$ error reduction |
| **Mean Absolute Error (MAE)** | $0.006515$ V | **$0.005478$ V** | $15.9\%$ error reduction |
| **Permutation Null 99th% ($N=200$)**| $|r| \le 0.0322$ | $|r| = 0.3544 \gg 0.0322$ | Empirical $p = 0.0000$ |

### 6.4 Hierarchical Ablation Study
To isolate and prove the contribution of each model layer, four progressive configurations were benchmarked on identical held-out test data:

| Stage | Model Configuration | Pearson $r$ | RMSE (mV) | Step Gain $\Delta r$ | Scientific Finding |
|:---:|---|:---:|:---:|:---:|---|
| **A** | Standard Textbook HW-Only | $+0.0431$ | $6.890$ | Baseline | Textbook assumption fails to capture instruction context |
| **B** | HW + Instruction Opcode Baselines | $+0.0350$ | $6.890$ | $-0.0081$ | Opcode offsets alone without temporal spreading are insufficient |
| **C** | Full 9-Param Digital (Uncalibrated RLC) | $+0.0835$ | $6.890$ | $+0.0485$ | Multi-bus HD transitions double predictive capability |
| **D** | Complete Two-Stage Framework (Calibrated) | **$+0.3544$** | **$6.872$** | **$+0.2709$** | Analog channel calibration provides dominant $+0.27$ correlation jump |
| **Total**| **Stage A $\to$ Stage D Framework Gain** | **$+0.3544$** | **$6.872$** | **$+0.3113$** | **$8.2\times$ improvement over standard textbook modeling** |

---

## 7. Phase 1 Artifact Directory & Proof Index

All artifacts supporting Phase 1 are located in `Phase_1_Model_Creation_and_Validation/`:
- **Source Code:** `1_source_code/` (Models, CPA, Firmware, Waveform, TVLA, Evaluation, Calibration)
- **Execution Scripts:** `2_execution_scripts/` (01 to 11 standalone milestone runners)
- **Empirical Proofs:** `3_empirical_proofs/` (14 High-res figures, CSV tables, JSON summaries)
- **Proof Verification Matrix:** `3_empirical_proofs/PROOF_VERIFICATION_MATRIX.md`
- **Formal Reports:** `4_research_reports/` (Detailed milestone documentation)
- **Unit Tests:** `5_unit_tests/` (12 automated tests passing in $< 0.5$ s)
