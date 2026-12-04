# Phase 6: Model Evaluation and Comparison Report
**Project:** Instruction-Aware Statistical Power Leakage Analysis Framework for ARM Cortex-M0  
**Date:** 2026-11-11  
**Investigator:** [Student name] (MSc candidate)  

---

## 1. Executive Summary

Phase 6 conducted a systematic comparison of candidate leakage models against measured physical power traces from the ARM Cortex-M0 target running `tiny-AES-c`. The models were evaluated across correlation strength, generalization to unseen validation sets ($N=8000$), fold-to-fold stability across five non-overlapping trace groups, resilience to additive noise, computational complexity, and memory consumption.

Key findings:
1. **Model Dominance:** The Hamming Weight of the S-box substitution intermediate ($HW(SBox(P \oplus K))$) overwhelmingly outperforms all alternative models, achieving $r = +0.3829$ in training ($N=2000$) and $r = +0.3976$ in validation ($N=8000$), maintaining Rank 1 with a high margin ($\Delta r = 0.2473$).
2. **AddRoundKey Intermediate Observable:** The input XOR intermediate $HW(P \oplus K)$ exhibits an observable leakage peak at **sample 2152** ($r = +0.2287$), preceding SubBytes by 133 samples.
3. **Register / Bus Transition Models:** Hamming Distance models ($HD(P, SBox(P \oplus K))$ and consecutive state transitions) failed to maintain Rank 1 in independent validation (ranks 84 and 256). In this microcontroller implementation, dynamic charging of the 8-bit bus during memory read (`LDRB`) dominates over sequential register overwrite switching.
4. **Noise Resilience:** The S-box HW model successfully maintains Rank 1 up to an injected noise standard deviation of $\sigma = 0.0020\,\text{V}$ (approx. $3\times$ the physical baseline noise standard deviation $\sigma_0 \approx 0.0007\,\text{V}$). Beyond $\sigma = 0.0050\,\text{V}$, candidate ranking degrades under $N=2000$ traces.
5. **Cross-Platform Generalization Warning:** In accordance with rigorous scientific practice, these models cannot be claimed to generalize across different microcontrollers, board layouts, or compiler settings without multi-target acquisition and cross-device calibration.

---

## 2. Comparative Evaluation Matrix

Evaluated across $N_{\text{train}} = 2000$ and $N_{\text{val}} = 8000$ traces (Sample window: $2100 \dots 2600$):

| Candidate Leakage Model | Training Top Candidate | Training Peak Correlation ($r$) | Peak Sample Index | Training Margin ($\Delta r$) | Validation Correlation ($r$) | Validation Rank of Target | 5-Fold Stability ($\text{CV}$) | Compute Time ($N=2000$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Basic HW: $SBox(P \oplus K)$** | `0xCA` | $\mathbf{+0.3829}$ | 2285 | $\mathbf{0.2473}$ | $\mathbf{+0.3976}$ | **Rank 1** | $\mathbf{0.0698}$ | $410\,\text{ms}$ |
| **AddRoundKey HW: $P \oplus K$** | `0xCA` | $+0.2287$ | 2152 | $0.0000$ | $-0.2081$ | Rank 4 | $0.0807$ | $395\,\text{ms}$ |
| **Register Overwrite: $HD(P, SBox)$** | `0x3B` | $-0.1604$ | 2215 | $0.0035$ | $-0.1337$ | Rank 84 | $0.9034$ | $420\,\text{ms}$ |
| **Sequential State: $HD(SBox_0, SBox_4)$** | `0xEF` | $-0.1539$ | 2215 | $0.0162$ | $+0.1402$ | Rank 256 | $0.0000$ | $415\,\text{ms}$ |

---

## 3. Resilience to Injected Additive Noise

Simulated additive Gaussian noise $\mathcal{N}(0, \sigma^2)$ evaluated on $N=2000$ traces for byte 0 candidate `0xCA`:

| Noise Standard Deviation ($\sigma$) | Estimated SNR ($\sigma_{\text{clean}} / \sigma_{\text{noise}}$) | Top Candidate | Observed Correlation ($r$) | Margin ($\Delta r$) | Target Rank | Key Recovery Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$0.0000\,\text{V}$ (Baseline)** | $\infty$ | `0xCA` | $+0.3829$ | $0.2473$ | **Rank 1** | Successful |
| **$0.0010\,\text{V}$** | $0.72$ | `0xCA` | $-0.2488$ | $0.1404$ | **Rank 1** | Successful |
| **$0.0020\,\text{V}$** | $0.36$ | `0xCA` | $-0.1395$ | $0.0331$ | **Rank 1** | Successful |
| **$0.0050\,\text{V}$** | $0.14$ | `0xEE` | $-0.1007$ | $0.0006$ | Rank 4 | Failed ($N=2000$) |
| **$0.0100\,\text{V}$** | $0.07$ | `0x06` | $-0.1057$ | $0.0090$ | Rank 47 | Failed ($N=2000$) |
| **$0.0200\,\text{V}$** | $0.04$ | `0xF0` | $-0.0985$ | $0.0031$ | Rank 63 | Failed ($N=2000$) |

Figure saved at `results/noise_sensitivity_analysis.png`.

---

## 4. Phase 6 Deliverable Summary

- Evaluation Script: `scripts/run_phase6_evaluation.py`.
- Metrics CSV: `results/model_evaluation_metrics.csv`.
- Summary JSON: `results/phase6_evaluation_summary.json`.
- Plot: `results/noise_sensitivity_analysis.png`.

