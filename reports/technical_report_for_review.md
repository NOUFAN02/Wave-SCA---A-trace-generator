# A Waveform-Level Instruction Leakage Simulator for ARM Cortex-M0, Calibrated from Measured Power Traces

**Author:** [Student name] (MSc candidate)
**For review by:** [Assistant Professor name]
**Date:** 2026-11-28
**Target:** ARM Cortex-M0 (ARMv6-M, Thumb), `tiny-AES-c`, AES-128, fixed key `CA FE BA BE DE AD BE AF CA FE BA BE DE AD BE AF`

---

## Abstract

We present a simulator that maps a firmware binary and its input to a **continuous, sample-level
power trace** for a specific ARM Cortex-M0 measurement setup, including the data-dependent
(key) leakage an attacker exploits. A deterministic instruction-set emulator supplies the
instruction stream and its data; a learned, physically motivated regression model turns each
instruction into a time-domain voltage pulse. All model parameters are fitted from measured
traces by ridge regression. Trained only on the first AES round, the model predicts the measured
waveform of the nine unseen rounds with coefficient of determination $R^2=0.61$, versus $0.42$
for a re-implemented ABBY/ELMO-style cycle-level model and $0.15$ for ELMO's published
coefficients on the same data. It reproduces the measured first-order leakage of all four
round-1 operations for all 16 key bytes, and enables a profiled attack from a small measurement
budget. This report responds to the four review comments: it gives the continuous-tracing
formulation (§3) with a complete notation table (§3.5), states the data split and evaluation in
technical terms (§4), consolidates all quantitative results into tables (§5), and details the
machine-learning model with an architecture diagram (§6, Fig. 1).

---

## 1. Problem statement

A side-channel **leakage simulator** predicts a device's power trace from code, so that
data-dependent leakage can be assessed without repeated physical measurement. Existing
instruction-level simulators for the Cortex-M (ELMO [McCann et al., USENIX 2017]; ABBY
[Bazangani et al., ePrint 2021/1569]) output **one value per instruction or clock cycle**. We
instead synthesise the **continuous waveform** $v(t)$ at the oscilloscope's sample rate, because
the physical trace is shaped by the analog power-delivery network and probe (ringing spanning
tens of samples per cycle), which a one-value-per-cycle model cannot represent.

Two deployment goals motivate the work: (i) **leakage evaluation** of candidate firmware without
re-measurement; (ii) **data-efficient profiling**, i.e. generating synthetic profiling traces
from a small real-trace budget.

---

## 2. System overview (process flow)

The pipeline (Fig. 1) has a **deterministic front end** and a **learned back end**.

1. **Emulation.** The firmware binary is executed in an ARMv6-M emulator (Unicorn). For each
   executed instruction $e$ it yields the mnemonic, start cycle $c_e$, and the data it handles
   (register transitions, memory bus values).
2. **Feature extraction.** Each instruction is reduced to a feature vector $x_e$ (instruction
   group, pipeline context, and five numeric *switching* features; §3).
3. **Timing.** A single affine map places each instruction on the sample axis (Eq. 1).
4. **Learned synthesis.** Each instruction stamps learned voltage pulses; data-dependent
   deviations add the leakage; coloured noise is added (Eqs. 2–6). Parameters are fitted by
   ridge regression on measured traces.
5. **Evaluation.** Synthetic traces are scored against measured traces by $R^2$, CPA/TVLA, and a
   profiled attack.

![Figure 1: Architecture / data-flow of the simulator.](figures/architecture.png)

*Figure 1. Deterministic front end (emulator + timing, blue) and learned back end (ridge-fitted
pulse kernels for shared waveform, data leakage and noise, green) feeding the continuous-waveform
synthesis (orange). Measured traces (purple) are used only to fit the back end and to evaluate.*

---

## 3. Continuous-tracing formulation

The synthetic voltage at sample index $t$ is the sum of a plaintext-independent **shared
waveform**, a data-dependent **leakage** term, and **noise**:

$$
v(t) \;=\; s(t) \;+\; d(t) \;+\; n(t). \tag{1a}
$$

### 3.1 Timing map

The emulator counts architectural cycles; the measurement samples faster. One affine map
converts an instruction's start cycle $c_e$ to its sample position:

$$
p_e \;=\; \mathrm{off} \;+\; \mathrm{spc}\cdot c_e, \qquad
\mathrm{spc} \;=\; \frac{T_{\text{round}}}{C_{\text{round}}} \;=\; \frac{16608}{1063} \;=\; 15.6237 . \tag{1}
$$

$\mathrm{spc}$ (samples per cycle) is obtained from the measured round period
$T_{\text{round}}$ and the emulated cycles per round $C_{\text{round}}$; $\mathrm{off}$ fixes the
first round-1 S-box access to its measured sample. A single global clock holds across all ten
rounds (verified in §5.1); no per-region time-warping is used.

### 3.2 Shared waveform

$$
s(t) \;=\; c \;+\; (T_{\mathrm{clk}} * h_{\mathrm{clk}})(t)
\;+\; \sum_{g\in\mathcal{G}} (T_g * h_g)(t)
\;+\; \sum_{q\in\mathcal{Q}} (T_q * h_q)(t). \tag{2}
$$

Here $*$ denotes discrete convolution, and each $T$ is an **impulse train** that places a unit
spike at the sample position $p_e$ of the relevant instructions (fractional positions are split
linearly over the two adjacent samples):

$$
T_{g}(t)=\sum_{e:\,\mathrm{grp}(e)=g}\delta(t-p_e), \qquad
T_{\mathrm{clk}}(t)=\sum_{\text{cycles } j}\delta\!\big(t-(\mathrm{off}+\mathrm{spc}\cdot j)\big). \tag{3}
$$

$h_{\mathrm{clk}}$ is the per-cycle pulse; $h_g$ is the learned pulse shape of instruction group
$g$ (one per Thumb mnemonic, e.g. `ldrb@load_flash`); $h_q$ is the additional pulse contributed
by pipeline-context pair $q=(\text{previous class}\rightarrow\text{current class})$.

### 3.3 Data-dependent (key) leakage

$$
d(t) \;=\; \sum_{e}\sum_{f\in\mathcal{F}} \big(x_{e,f}-\bar{x}_{f}\big)\, k_{\mathrm{grp}(e),f}(t-p_e). \tag{4}
$$

$\mathcal{F}$ is the set of five **switching features** of instruction $e$ (register Hamming
distance, Hamming weight of the written register value, memory-data Hamming weight, memory-data
Hamming distance, memory-address Hamming distance); $x_{e,f}$ is the feature value for the
current input and $\bar{x}_f$ its mean over plaintexts, so only the data-dependent **deviation**
enters $d(t)$ (the mean is already in $s(t)$). $k_{g,f}$ is a learned leakage pulse, one per
(mnemonic group $g$, feature $f$). Features are Hamming weight/distance because dynamic CMOS
power is proportional to the number of switching bits,
$P_{\text{dyn}}=\alpha C V_{DD}^2 f$.

### 3.4 Noise

$$
n(t) \;=\; \sigma\,(w * \kappa)(t), \qquad w(t)\sim\mathcal{N}(0,1)\ \text{i.i.d.} \tag{5}
$$

$\sigma$ is the measured residual standard deviation ($\approx 0.72\,\mathrm{mV}$); $\kappa$ is a
finite-impulse-response colouring filter whose magnitude response equals the measured residual
noise spectrum, so synthetic noise matches the real noise in both level and spectral shape.

### 3.5 Kernel parameterisation and notation

Every pulse ($h_{\mathrm{clk}},h_g,h_q,k_{g,f}$) is expanded in a fixed smooth basis of
overlapping triangle functions $B$ (centres every $4$ samples) with learned weights $w$:

$$
h \;=\; B\,w. \tag{6}
$$

This limits the number of free parameters and enforces smoothness (physical pulses do not change
abruptly). Weights $w$ are obtained by ridge regression (§6).

**Notation (all symbols used above).**

| Symbol | Meaning |
|---|---|
| $t$ | sample index (overview-trace coordinate) |
| $v(t)$ | synthetic voltage at sample $t$ |
| $s(t),d(t),n(t)$ | shared-waveform, data-leakage, noise components of $v(t)$ |
| $e$ | an executed instruction |
| $c_e$ | start cycle of $e$ (emulator) |
| $p_e$ | sample position of $e$ (Eq. 1) |
| $\mathrm{off}$ | timing offset pinning the first S-box access |
| $\mathrm{spc}$ | samples per CPU cycle $=15.6237$ |
| $T_{\text{round}},C_{\text{round}}$ | measured samples / emulated cycles per AES round |
| $\mathrm{grp}(e)$ | instruction group of $e$ (Thumb mnemonic × memory class) |
| $\mathcal{G},\mathcal{Q},\mathcal{F}$ | sets of groups, pipeline-context pairs, switching features |
| $q$ | pipeline pair (previous class → current class) |
| $T_g,T_q,T_{\mathrm{clk}}$ | impulse trains (Eq. 3) |
| $*$ | discrete convolution |
| $\delta$ | unit impulse (split linearly over fractional positions) |
| $h_{\mathrm{clk}},h_g,h_q$ | learned pulse shapes (shared waveform) |
| $k_{g,f}$ | learned leakage pulse for group $g$, feature $f$ |
| $x_{e,f},\bar{x}_f$ | switching-feature value and its plaintext mean |
| $B,w$ | triangle basis matrix and learned weight vector (Eq. 6) |
| $c$ | constant baseline level |
| $\sigma,\kappa,w$ | noise level, colouring filter, white-noise draw (Eq. 5) |

---

## 4. Data and experimental protocol

### 4.1 Datasets

| Dataset | Shape | Coverage | Role |
|---|---|---|---|
| `trace_set_10k` | $10{,}000 \times 15{,}000$ | round 0 + round 1 ($\approx 9\%$ of the encryption) | fitting, per-trace evaluation, attack |
| `plaintext_new` | $10{,}000 \times 16$ | random plaintexts, fixed key | labels for all intermediates |
| `overview_trace` | $1 \times 181{,}831$ | all 10 rounds; Pearson $r=0.9955$ vs the dataset mean (i.e. effectively averaged) | waveform validation of rounds 2–10 |

The 15,000-sample dataset window begins at overview sample 10,000. Per-trace (data-dependent)
evaluation is therefore possible only in round 1; rounds 2–10 admit shape validation only (the
single overview capture carries no exploitable per-trace variance).

### 4.2 Split

| Split | Indices | Use |
|---|---|---|
| Training pool | 0–5999 | 1,500 traces drawn for kernel fitting |
| Validation | subset of the training pool | hyperparameter selection (ridge $\alpha$, kernel length, grouping) |
| Test (held-out) | 6000–6999 | all reported per-trace and CPA results |
| Reserve | 7000–9999 | unused |

Rounds 2–10 of the overview trace are never used for fitting or model selection; they are an
out-of-sample test. The "leave-MixColumns-out" test (§5.2) additionally excludes all round-1
MixColumns samples from the leakage fit.

### 4.3 Firmware identification

The device binary was unknown. Candidate builds (gcc 7.2–14, `-O0…-Os`) were compiled and scored
by four clock-independent timing ratios (round period, intra-/inter-column S-box stride, lead-in,
total length) against the measured trace. The unique match is **`tiny-AES-c`, gcc 7.2.1 `-Os`**
(worst-ratio error $1.9\%$; next build $>3\%$; the wrong build makes full-trace $R^2$ collapse,
§5.3 row A).

### 4.4 Evaluation metrics

Coefficient of determination $R^2 = 1 - \mathrm{SS_{res}}/\mathrm{SS_{tot}}$ on held-out samples;
Pearson $r$ per trace; CPA peak $|r|$ using the Hamming weight of an intermediate (mean over 16
bytes); and profiled-attack **guessing entropy** (mean rank of the true key byte) versus the
number of attack traces.

---

## 5. Results

### 5.1 Waveform accuracy (shape and timing)

Trained on round 1 only, evaluated on the measured overview trace.

| Region | Pearson $r$ | $R^2$ |
|---|---|---|
| Rounds 2–9 (unseen) | 0.80 | 0.62 |
| Round 10 (unseen, no MixColumns) | 0.73 | 0.53 |
| Whole encryption | 0.79 | 0.61 |

The ten measured round periods are $16{,}608\pm1$ samples, confirming the single global clock.

### 5.2 Key-leakage fidelity (round 1, 1,000 held-out traces)

CPA peak $|r|$ with the Hamming weight of each intermediate, mean over 16 bytes.

| Operation | ELMO (published) | ABBY-style (refit) | **Ours** | Measured |
|---|---|---|---|---|
| AddRoundKey$_0$ ($P\oplus K$) | 0.140 | 0.267 | 0.299 | 0.343 |
| SubBytes ($\mathrm{SBox}(P\oplus K)$) | 0.166 | 0.380 | 0.393 | 0.408 |
| MixColumns | 0.139 | 0.404 | 0.413 | 0.417 |
| AddRoundKey$_1$ ($\mathrm{MC}\oplus K_1$) | 0.129 | 0.176 | 0.178 | 0.177 |
| **Leave-MixColumns-out:** MixColumns | 0.151 | 0.409 | 0.382 | 0.417 |

The noise floor of a CPA peak at 1,000 traces is $|r|\approx0.12$. CPA on 1,000 synthetic traces
recovers the full key.

### 5.3 Baseline comparison (identical firmware, timing, split, metrics)

| Metric | ELMO (published) | ABBY-style (refit) | **Ours** |
|---|---|---|---|
| Rounds 2–10 waveform $R^2$ | 0.151 | 0.417 | **0.611** |
| Rounds 2–10 waveform $r$ | 0.392 | 0.713 | **0.791** |
| Round-1 held-out $R^2$ (mean trace) | 0.134 | 0.415 | **0.518** |

ELMO's coefficients, fitted on a different board, do not transfer (leakage near the noise floor;
957 of 6,220 executed instructions are unprofiled by ELMO), evidencing that leakage models must
be calibrated per device.

### 5.4 Ablation (same protocol for every row)

Waveform:

| Configuration | Round-1 held-out $R^2$ | Rounds 2–10 $R^2$ |
|---|---|---|
| A. Wrong build (gcc 12 `-O2`) | $-0.252$ | 0.037 |
| B. Correct build, per-mnemonic pulses, short | 0.233 | 0.213 |
| C. + long smooth pulses | 0.395 | 0.384 |
| **D. + pipeline context (final)** | **0.518** | **0.611** |
| E. + CPA-landmark stall corrections | 0.410 | 0.322 |
| R. One value per instruction (ABBY/ELMO-style) | 0.415 | 0.417 |

Key leakage (MixColumns CPA peak $|r|$, measured 0.417):

| Configuration | ARK$_0$ | SubBytes | MixColumns | Leave-MC-out |
|---|---|---|---|---|
| Per-class kernels | 0.136 | 0.335 | 0.164 | 0.150 |
| Per-mnemonic + written-value HW | 0.155 | 0.374 | 0.218 | 0.273 |
| **+ leakage kernels from $-90$ samples (final)** | **0.299** | **0.393** | **0.413** | **0.382** |

The timeline offset in the last row reflects that the measured leak occurs $\approx4$ cycles
before the emulated instruction nominally carrying it (the round-1 S-box CPA peak corresponds to
the *store* of the S-box output, not the table load).

### 5.5 Data-efficient profiled attack

Templates per key byte (pooled-covariance Gaussian over SNR-selected points of interest); attack
on held-out real traces 6000–6999; guessing entropy averaged over 16 bytes.

| Profiling source | Bytes recovered (GE$\le$1.5) | Median attack traces |
|---|---|---|
| 4,000 real profiling traces | 16/16 | 75 |
| 500 real profiling traces | 12/16 | 75 |
| **Synthetic from 500 real traces (ours)** | **16/16** | 75 |

Fitting the simulator on 500 real traces and generating synthetic profiling traces matches a
4,000-trace real profiling set and recovers 4 more bytes than the 500 real traces used directly.

---

## 6. Machine-learning model

### 6.1 Model class and rationale

The learned back end is a **regularised linear regression (ridge regression)**; there is no
neural network. Linearity follows the additive CMOS switching-power model, yields
**interpretable** per-instruction pulse shapes, and trains in minutes without a GPU. (ABBY reports
a comparable linear model at $R^2_{\text{adj}}\approx0.58$ and an MLP at $r^2\approx0.77$ on its
per-cycle data; an MLP back end on the same features is identified as future work, §7.)

### 6.2 Design matrix

For a window of samples, the regressors are the lagged impulse trains of §3 convolved with the
triangle basis $B$. Writing all stacked columns as $X$ and the measured target as $y$:

- **Shared waveform:** columns are the clock train, each group train $T_g$, and each pipeline-pair
  train $T_q$, each expanded over the basis; target is the measured **mean** trace of round 1.
  Lag support $[-10,150]$ samples, basis step 4 ($\approx862$ parameters).
- **Data leakage:** columns are, per (group, feature), the train of switching-feature deviations
  expanded over the basis; target is the per-trace residual (measured trace $-$ mean). Lag support
  $[-90,130]$ samples ($\approx1{,}152$ parameters); the wider negative support captures the
  $\approx4$-cycle leak offset (§5.4).

### 6.3 Estimator

Weights minimise the penalised least-squares objective

$$
\hat{w} \;=\; \arg\min_{w}\; \lVert X w - y\rVert_2^2 \;+\; \lambda\,\lVert w\rVert_2^2,
\qquad \hat{w} \;=\; (X^\top X + \lambda I)^{-1} X^\top y, \tag{7}
$$

with $\lambda$ set from the training-set scale. Because instruction timing is data-independent,
the leakage normal equations $X^\top X$ and $X^\top y$ are accumulated from per-trace sufficient
statistics, so thousands of traces are fitted without forming full per-trace design matrices.

### 6.4 Training procedure

1. Emulate the training plaintexts; cache features $x_{e,f}$.
2. Fit the shared kernels on the round-1 mean trace (Eq. 2).
3. Fit the leakage kernels on per-trace residuals (Eq. 4) via Eq. 7.
4. Fit the noise $(\sigma,\kappa)$ from the post-fit residuals (Eq. 5).
5. Select $\lambda$, kernel length and grouping on the validation split; report on the held-out
   test split.

Hyperparameters (selected on validation): shared $\lambda=0.1$, leakage $\lambda=10^{-2}$, basis
step 4; mnemonic-level grouping; pipeline context = previous instruction class.

---

## 7. Limitations and future work

1. Single device, measurement setup, firmware (`tiny-AES-c`) and key.
2. Key-leakage is **measured** only in round 1; rounds 2–10 share identical code and are
   **predicted** but cannot be validated per-trace (no full-length per-plaintext measurements).
3. Rounds 2–10 validate the mean waveform only; $\approx39\%$ of their variance is unexplained,
   with the tallest peaks under-predicted.
4. For key leakage the gain over the cycle-level baseline is modest; on code excluded from the fit
   the lower-parameter baseline generalises marginally better ($0.409$ vs $0.382$).
5. Generalisation to other firmware is untested; pulse shapes exist only for instructions present
   in AES.

Future work: an MLP leakage back end (§6.1); validation on a masked implementation and a second
device; and a hybrid that shares pulse shapes across similar instructions to improve
generalisation.

---

## 8. Reproducibility

All results are regenerated from the measured data by the scripts in `scripts/` (firmware
identification `scripts/build_id/`, waveform model `scripts/timing/full_trace_model_v2.py`,
leakage model and round-1 test `scripts/simulator/`, baselines `scripts/baseline/`, ablation
`scripts/ablation/`, profiled attack `scripts/simulator/profiled_attack_v2.py`). Current status
and numbers are consolidated in `docs/PROJECT_STATUS.md`.
