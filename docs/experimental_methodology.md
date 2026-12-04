# Experimental Methodology & Statistical Framework

**Project:** Instruction-Aware Statistical Power Leakage Analysis Framework for ARM Cortex-M0  
**Author:** [Student name] (MSc candidate)  

---

## 1. Physical Foundations of Power Leakage in CMOS Microcontrollers

In CMOS digital circuits, power dissipation comprises static leakage current and dynamic switching current:
$$P_{\text{total}} = P_{\text{static}} + P_{\text{dynamic}} = I_{\text{leak}} V_{DD} + \alpha C_L V_{DD}^2 f_{\text{clk}}$$
where $\alpha$ is the switching activity factor, $C_L$ is the load capacitance, $V_{DD}$ is the supply voltage, and $f_{\text{clk}}$ is the clock frequency.

In synchronous microcontrollers like the ARM Cortex-M0:
1. **Hamming Weight (HW) Model:** Dynamic power consumption during a bus precharge or register write is proportional to the number of bits driven to logic high:
   $$P_{\text{HW}}(x) = a \cdot \text{HW}(x) + b + \epsilon$$
   where $\text{HW}(x) = \sum_{j=0}^{7} x_j$.
2. **Hamming Distance (HD) Model:** Dynamic power consumption across state transitions (e.g., register overwrite or sequential bus switching from state $x_1$ to $x_2$) is proportional to the number of bit toggles:
   $$P_{\text{HD}}(x_1, x_2) = a \cdot \text{HW}(x_1 \oplus x_2) + b + \epsilon$$

---

## 2. Cryptographic Intermediates in AES-128

For AES-128 encryption with 16-byte plaintext $P$ and 16-byte initial round key $K$:
1. **AddRoundKey Intermediate:**
   $$W_0[i] = P[i] \oplus K[i], \quad i \in \{0, \dots, 15\}$$
2. **SubBytes Intermediate:**
   $$S_0[i] = \text{SBox}(W_0[i]) = \text{SBox}(P[i] \oplus K[i])$$
Because the AES S-box is a non-linear bijection (inverse in $\text{GF}(2^8)$ followed by affine transformation), the hypothetical Hamming Weight values $\text{HW}(\text{SBox}(P[i] \oplus k))$ for wrong key guesses $k \neq K[i]$ behave as independent pseudo-random variables uncorrelated with physical measurements.

---

## 3. Correlation Power Analysis (CPA) Formulation

Let $\mathbf{T} \in \mathbb{R}^{N \times M}$ be the matrix of $N$ measured power traces over $M$ time samples, and let $\mathbf{H} \in \mathbb{R}^{N \times 256}$ be the matrix of hypothetical leakage values for all 256 candidate values of key byte $K[i]$.

The sample Pearson correlation coefficient between key guess $k \in \{0, \dots, 255\}$ and time sample $t \in \{0, \dots, M-1\}$ is:
$$\rho_{k, t} = \frac{\sum_{n=1}^{N} (H_{n, k} - \bar{H}_k)(T_{n, t} - \bar{T}_t)}{\sqrt{\sum_{n=1}^{N} (H_{n, k} - \bar{H}_k)^2} \sqrt{\sum_{n=1}^{N} (T_{n, t} - \bar{T}_t)^2}}$$

### Vectorized Matrix Computation
Let $\tilde{\mathbf{H}} = \mathbf{H} - \mathbf{1}_N \bar{\mathbf{h}}^T$ and $\tilde{\mathbf{T}} = \mathbf{T} - \mathbf{1}_N \bar{\mathbf{t}}^T$ be the centered matrices.
The correlation matrix $\mathbf{R} \in \mathbb{R}^{256 \times M}$ is evaluated as:
$$\mathbf{R} = \frac{\tilde{\mathbf{H}}^T \tilde{\mathbf{T}}}{\|\tilde{\mathbf{H}}\|_2 \otimes \|\tilde{\mathbf{T}}\|_2}$$
To process massive datasets ($1.12\,\text{GB}$) without exhausting system RAM, samples are partitioned into contiguous blocks of $B=500$ samples, streaming traces directly via operating system memory-mapping (`mmap`).

---

## 4. Hypothesis Testing and Multiple Testing Corrections

### Null Hypothesis
Under the null hypothesis $H_0: \rho = 0$ (incorrect key hypothesis or uninformative time sample), the sample correlation follows a Student's $t$-distribution with $N-2$ degrees of freedom:
$$t = \rho \sqrt{\frac{N-2}{1-\rho^2}} \sim t(N-2) \approx \mathcal{N}(0, 1) \quad (\text{for } N \ge 2000)$$
The nominal standard deviation is $\sigma_\rho \approx \frac{1}{\sqrt{N}}$.

### Multiple Testing Selection Bias (Bonferroni & Extreme Value Analysis)
When evaluating $K = 256$ key hypotheses across $M = 15,000$ time samples, the total number of simultaneous statistical tests is:
$$N_{\text{tests}} = K \times M = 256 \times 15,000 = 3,840,000$$
To guarantee a Family-Wise Error Rate (FWER) bounded by $\alpha = 0.05$, the Bonferroni-corrected significance threshold is:
$$\alpha_{\text{corrected}} = \frac{\alpha}{K \cdot M} = \frac{0.05}{3.84 \times 10^6} \approx 1.302 \times 10^{-8}$$
The critical standard normal quantile is:
$$z_{\text{crit}} = \Phi^{-1}\left(1 - \frac{\alpha_{\text{corrected}}}{2}\right) \approx 5.686$$
The critical correlation threshold for $N = 2000$ traces is:
$$\rho_{\text{crit}} = \frac{z_{\text{crit}}}{\sqrt{N}} = \frac{5.686}{\sqrt{2000}} \approx 0.1271$$
Any candidate correlation satisfying $|\rho| > 0.1271$ rejects the null hypothesis at $p < 0.05$ across the entire hypothesis and temporal search space.

### Monte Carlo Permutation Control
To establish an empirical, non-parametric null distribution:
1. Permute the plaintext assignment labels randomly relative to the trace indices: $\tilde{\mathbf{P}} = \pi(\mathbf{P})$.
2. Recompute the full CPA correlation across all 256 key hypotheses.
3. Record the maximum absolute correlation: $\rho_{\text{null\_max}} = \max_k |\rho_{k, t}|$.
4. Repeat across $B = 100$ independent random permutations to calculate the empirical 95th and 99th percentiles of spurious correlation.

---

## 5. Waveform Modeling: Bipolar Impulse Response

Physical power measurements captured via AC coupling or high-pass differential probes behave as linear time-invariant (LTI) systems with impulse response $h(t)$.
An instantaneous switching event $q(t) = \delta(t) \cdot \text{HW}(x)$ produces an output voltage:
$$v(t) = q(t) * h(t) = \text{HW}(x) \cdot e^{-\gamma t} \sin(\omega_0 t)$$
where:
- $\omega_0 = \frac{2\pi}{T_{\text{res}}}$ corresponds to the RLC supply rail resonance ($T_{\text{res}} \approx 39$ samples).
- The initial excursion ($t \approx 0 \dots 10$) yields positive correlation $\rho > 0$ with $\text{HW}$.
- The inductive rebound ($t \approx 35 \dots 45$) yields negative correlation $\rho < 0$ with $\text{HW}$.

This mathematical model explains the dual peaks observed at samples 2285 ($r = +0.395$) and 2324 ($r = -0.361$).

