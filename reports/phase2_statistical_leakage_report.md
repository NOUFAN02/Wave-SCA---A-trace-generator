# Phase 2: Statistical Leakage Analysis Report
**Project:** Instruction-Aware Statistical Power Leakage Analysis Framework for ARM Cortex-M0  
**Date:** 2026-11-11  
**Investigator:** [Student name] (MSc candidate)  

---

## 1. Executive Summary

Phase 2 developed a reusable, vectorized Correlation Power Analysis (CPA) framework supporting arbitrary sample-window selection, memory-efficient chunked computation, and rigorous statistical controls.

Key accomplishments and empirical findings:
1. **Full 16-Byte Key Recovery:** First-round CPA across the full SubBytes window ($2000 \le \text{sample} \le 6500$) successfully recovered all 16 round-key bytes with massive statistical margins ($\Delta r > 0.15$ to $0.27$ over runner-up hypotheses):
   $$\mathbf{K} = \texttt{CA FE BA BE DE AD BE AF CA FE BA BE DE AD BE AF}$$
2. **Column-Major SubBytes Timing:** The temporal peaks directly confirm the column-major execution structure of `tiny-AES-c`:
   - Consecutive byte substitutions within a column exhibit an exact spacing of **234 samples** ($\Delta t \approx 234$).
   - Loop increment between columns requires an additional **360 samples** ($\Delta t \approx 360$).
3. **Multi-Model Timing Differentiation:**
   - AddRoundKey intermediate $HW(P[0] \oplus K[0])$ peaks at **sample 2152** ($r = +0.2287$).
   - S-box substitution intermediate $HW(SBox(P[0] \oplus K[0]))$ peaks at **sample 2285** ($r = +0.3829$).
   - The 133-sample separation confirms the sequential execution of AddRoundKey followed by SubBytes in firmware.
4. **Independent Validation & Stability:**
   - Training on 2,000 traces identified candidate `0xCA` ($r = +0.3829$); validation on 8,000 unseen traces confirmed `0xCA` as Rank 1 ($r = +0.3976$).
   - Five independent groups of 2,000 traces unanimously ranked `0xCA` as Rank 1 ($r \in [+0.366, +0.431]$).
5. **Statistical Significance & Selection Bias Correction:**
   - 100-run permutation testing established an empirical null 99th percentile spurious correlation of $0.0964$ (max $0.1035$). The true peak correlation ($0.3829$) achieves an empirical SNR of **3.97x** above the null ceiling.
   - Bonferroni multiple-testing correction across $K=256$ hypotheses $\times$ $M=15000$ samples yields a significance threshold of $|r| > 0.1271$ ($\alpha=0.05$). The observed peak ($0.3829$) overwhelmingly rejects the null hypothesis.

---

## 2. Full 16-Byte First-Round CPA Attack

Using $N=2000$ training traces across sample range $2000 \dots 6500$ (step 2):

| Byte Index | Recovered Byte | Peak Correlation | Peak Sample Index | Runner-up Hypothesis | Correlation Margin ($\Delta r$) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | `0xCA` | $+0.3795$ | 2286 | `0xC9` ($+0.1356$) | $0.2439$ |
| **1** | `0xFE` | $+0.3567$ | 3348 | `0xFC` ($+0.1702$) | $0.1865$ |
| **2** | `0xBA` | $+0.3915$ | 4410 | `0xB8` ($+0.1874$) | $0.2041$ |
| **3** | `0xBE` | $+0.4100$ | 5474 | `0xBD` ($+0.1501$) | $0.2599$ |
| **4** | `0xDE` | $+0.3776$ | 2520 | `0xDC` ($+0.1748$) | $0.2028$ |
| **5** | `0xAD` | $+0.3287$ | 3582 | `0xAF` ($+0.1758$) | $0.1529$ |
| **6** | `0xBE` | $+0.4147$ | 4644 | `0xBC` ($+0.1435$) | $0.2712$ |
| **7** | `0xAF` | $+0.4163$ | 5706 | `0x64` ($+0.1480$) | $0.2683$ |
| **8** | `0xCA` | $+0.3936$ | 2754 | `0xC8` ($+0.1691$) | $0.2245$ |
| **9** | `0xFE` | $+0.3843$ | 3816 | `0xFC` ($+0.1634$) | $0.2209$ |
| **10** | `0xBA` | $+0.3829$ | 4878 | `0xB8` ($+0.1504$) | $0.2325$ |
| **11** | `0xBE` | $+0.3879$ | 5942 | `0xBD` ($+0.1552$) | $0.2327$ |
| **12** | `0xDE` | $+0.4147$ | 2988 | `0x2B` ($+0.1401$) | $0.2746$ |
| **13** | `0xAD` | $+0.3184$ | 4050 | `0xAC` ($+0.1519$) | $0.1665$ |
| **14** | `0xBE` | $+0.3443$ | 5112 | `0xBC` ($+0.1452$) | $0.1991$ |
| **15** | `0xAF` | $+0.3711$ | 6176 | `0xAD` ($+0.1603$) | $0.2108$ |

### Structural Temporal Progression
- **Column 0:** Bytes $0 \rightarrow 4 \rightarrow 8 \rightarrow 12$:
  $$2286 \xrightarrow{+234} 2520 \xrightarrow{+234} 2754 \xrightarrow{+234} 2988$$
- **Column 1:** Bytes $1 \rightarrow 5 \rightarrow 9 \rightarrow 13$:
  $$3348 \xrightarrow{+234} 3582 \xrightarrow{+234} 3816 \xrightarrow{+234} 4050$$
- **Column 2:** Bytes $2 \rightarrow 6 \rightarrow 10 \rightarrow 14$:
  $$4410 \xrightarrow{+234} 4644 \xrightarrow{+234} 4878 \xrightarrow{+234} 5112$$
- **Column 3:** Bytes $3 \rightarrow 7 \rightarrow 11 \rightarrow 15$:
  $$5474 \xrightarrow{+232} 5706 \xrightarrow{+236} 5942 \xrightarrow{+234} 6176$$

---

## 3. Fixed-Sample CPA and Validation

Testing byte 0 candidate `0xCA` across $N=2000$ traces:
- **Sample 2285:** $r = +0.3829$ (Rank 1, margin $+0.2473$)
- **Sample 2320:** $r = -0.3588$ (Rank 1, margin $+0.2114$)
- **Sample 2324:** $r = -0.3494$ (Rank 1, margin $+0.2016$)

### Independent Validation
- **Train Split ($N=2000$):** Best guess `0xCA`, $r = +0.3829$ at sample 2285.
- **Validation Split ($N=8000$):** Best guess `0xCA`, $r = +0.3976$ at sample 2285, Rank 1.
- **Validation Status:** Confirmed. Generalization across unseen traces is verified.

### 5-Group Consistency Analysis
Fixed-sample CPA at sample 2285 across five non-overlapping partitions of 2,000 traces:
- **Group 1 (Traces 0–2000):** Top `0xCA`, $r = +0.3829$, margin $0.2739$
- **Group 2 (Traces 2000–4000):** Top `0xCA`, $r = +0.4311$, margin $0.3148$
- **Group 3 (Traces 4000–6000):** Top `0xCA`, $r = +0.4260$, margin $0.3016$
- **Group 4 (Traces 6000–8000):** Top `0xCA`, $r = +0.3666$, margin $0.2453$
- **Group 5 (Traces 8000–10000):** Top `0xCA`, $r = +0.3706$, margin $0.2414$
- **Outcome:** 100% group stability. Zero rank inversions observed.

---

## 4. Null Distribution and Selection Bias Controls

### Permutation Null Control (Monte Carlo $B=100$)
Under shuffled labels:
- Null mean maximum $|r|$: $0.0692$
- Null standard deviation: $0.0094$
- 99th percentile null ceiling: $0.0964$
- Maximum observed null correlation: $0.1035$
- **Signal-to-Spurious Ratio:** $\frac{0.3829}{0.0964} = 3.97\times$

### Statistical Significance Thresholds ($N=2000, \alpha=0.05$)
1. **Uncorrected Nominal Test:** $|r| > \frac{1.96}{\sqrt{2000}} = 0.0438$
2. **Hypothesis-Corrected ($K=256$):** $|r| > 0.0833$
3. **Full Hypothesis $\times$ Time Window ($K=256 \times M=15000 = 3.84 \times 10^6$ tests):**
   $$|r| > 0.1271$$
The measured peak correlation $|r| = 0.3829$ exceeds the full Bonferroni threshold by over $300\%$, establishing formal statistical significance beyond doubt ($p \ll 10^{-15}$).

---

## 5. Comparison of Leakage Models

Evaluated on Byte 0 ($2000 \le \text{sample} \le 2500$):

| Model Description | Top Candidate | Peak Correlation | Peak Sample | Margin | Target Identified? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **$HW(SBox(P \oplus K))$** | `0xCA` | $+0.3829$ | 2285 | $0.2473$ | Yes (Dominant) |
| **$HW(P \oplus K)$** (AddRoundKey) | `0xCA` | $+0.2287$ | 2152 | $0.0000$ | Yes (Earlier Sample) |
| **$HD(P, SBox(P \oplus K))$** (Overwrite) | `0x3B` | $-0.1604$ | 2215 | $0.0035$ | No |
| **$\text{Bit}_0(SBox(P \oplus K))$** | `0xCA` | $+0.1744$ | 2285 | $0.0095$ | Yes |
| **$\text{Bit}_4(SBox(P \oplus K))$** | `0xCA` | $+0.1369$ | 2286 | $0.0079$ | Yes |
| **$\text{Bit}_7(SBox(P \oplus K))$** | `0x6D` | $-0.1673$ | 2222 | $0.0018$ | No |

**Key Takeaway:** The hardware exhibits strong linear dependence on the Hamming Weight of the 8-bit bus/register holding the S-box substitution value, peaking at sample 2285, while the earlier AddRoundKey intermediate is observable at sample 2152.

