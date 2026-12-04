# Phase 1: Dataset Investigation Report
**Project:** Instruction-Aware Statistical Power Leakage Analysis Framework for ARM Cortex-M0  
**Date:** 2026-11-11  
**Investigator:** [Student name] (MSc candidate)  

---

## 1. Executive Summary

A comprehensive investigation of the project workspace (`E:\PG\Model`), cryptographic implementation source code (`tiny-AES-c/`), plaintext datasets, and power trace acquisitions was conducted. The goal was to establish verified physical and algorithmic parameters without fabricating undocumented metadata.

Key findings include:
1. **Target Algorithm:** AES-128 is identified from `tiny-AES-c/aes.h` (`#define AES128 1`), single 16-byte block structure, and first-round CPA exploitability.
2. **Cipher Mode:** Direct block cipher execution on plaintext $P$ is established. CTR mode is mathematically and empirically excluded because $P$ directly correlates with the first-round S-box substitution intermediate ($r \approx 0.395$). The mode is either standard ECB encryption (`AES_ECB_encrypt`) or CBC with a constant zero IV.
3. **Trace Structure:** The full overview recording (`overview_trace.npy`, 181,831 samples) contains the complete execution envelope. The 10,000-trace attack dataset (`trace_set_10k.npy`, $10000 \times 15000$, float64, 1.12 GB) corresponds exactly to the time window starting at sample **10,000** of the overview trace ($r = 0.9955$), capturing the initialization and first round(s) of AES.
4. **Alignment & Preprocessing:** Traces exhibit zero lag across sampled traces with cross-correlations exceeding 0.99, indicating precise hardware trigger alignment. AC coupling or high-pass DC-offset removal is evident (mean amplitude $0.000295\,\text{V}$).
5. **Collection Metadata Classification:** Firmware compilation parameters (optimization level, compiler version), MCU clock frequency, and oscilloscope sampling parameters are not documented in the repository and are formally classified as **UNKNOWN**.

---

## 2. Inventory of Existing Workspace Artifacts

| File / Directory | Size | Description | Verified Status |
| :--- | :--- | :--- | :--- |
| `trace_set_10k.npy` | 1,200,000,128 B (1.118 GB) | 10,000 power/EM traces $\times$ 15,000 time samples (float64) | Primary experimental trace dataset |
| `overview_trace.npy` | 1,454,776 B (1.387 MB) | Single 1D trace with 181,831 samples (float64) | Full execution trace containing pre-trigger, execution, and post-trigger |
| `plaintext_new.txt` | 329,999 B (322.3 KB) | 10,000 lines of 32-character hex strings (16 bytes each) | Input plaintexts |
| `tiny-AES-c/` | Git repo (commit `2385675`) | Kokke's portable C implementation of AES-128/192/256 | Target cryptographic implementation |
| `baseline_cpa.py` | 3,018 B | Prototype CPA attacking byte 0 across samples with step 4 | Baseline script |
| `validate_cpa.py` | 2,092 B | Independent validation on traces 2000..9999 at sample 2320 | Baseline script |
| `key_rank_by_group.py` | 1,671 B | 5-fold group consistency analysis for byte 0 | Baseline script |
| `plot_leakage_profile.py` | 2,391 B | Full 15,000-sample correlation profile for byte 0 candidate `0xCA` | Baseline script |

---

## 3. Cryptographic Implementation and Configuration Analysis

### 3.1 Implementation Identity
- **Repository:** `https://github.com/kokke/tiny-AES-c`
- **Upstream Commit:** `2385675` ("Run CI nightly")
- **Integrity:** `git status` verifies the working tree is completely unmodified relative to upstream.
- **Architectural Characteristic:** Byte-oriented table lookup implementation. State is represented as a $4 \times 4$ byte matrix `uint8_t state[4][4]`.

### 3.2 Key Size and Round Count
Inspection of `tiny-AES-c/aes.h`:
```c
#define AES128 1
//#define AES192 1
//#define AES256 1
```
- In `aes.h`, `AES128` is enabled, setting `Nk = 4` (4 words / 16 bytes key length) and `Nr = 10` (10 rounds).
- Key expansion buffer size: `AES_keyExpSize = 176` bytes ($11 \times 16$ round key bytes).

### 3.3 State Matrix Memory Layout and Execution Sequencing
In `tiny-AES-c/aes.c`:
- State typedef: `typedef uint8_t state_t[4][4];`
- `AddRoundKey`:
  ```c
  for (i = 0; i < 4; ++i) {
      for (j = 0; j < 4; ++j) {
          (*state)[i][j] ^= RoundKey[(round * Nb * 4) + (i * Nb) + j];
      }
  }
  ```
- `SubBytes`:
  ```c
  for (i = 0; i < 4; ++i) {
      for (j = 0; j < 4; ++j) {
          (*state)[j][i] = getSBoxValue((*state)[j][i]);
      }
  }
  ```
**Critical Discovery:** In `SubBytes()`, the outer loop `i` indexes columns and the inner loop `j` indexes rows: `(*state)[j][i]`. Consequently, byte substitution executes in column-major order:
$$\text{Byte } 0 \rightarrow 4 \rightarrow 8 \rightarrow 12 \rightarrow 1 \rightarrow 5 \rightarrow 9 \rightarrow 13 \rightarrow 2 \rightarrow 6 \rightarrow 10 \rightarrow 14 \rightarrow 3 \rightarrow 7 \rightarrow 11 \rightarrow 15$$
This explains the temporal separation of leakage peaks for different byte positions in the measured waveform.

### 3.4 Encryption Mode and Initialization Vector (IV) Investigation
1. **CTR Mode Evaluation:**
   - In Counter (CTR) mode, the cipher encrypts an incrementing counter block $\text{IV} \parallel \text{CTR}$, and the keystream is XORed with plaintext: $C = P \oplus E_K(\text{IV} \parallel \text{CTR})$.
   - If CTR mode were active, the first-round S-box input would be $\text{IV} \parallel \text{CTR} \oplus K$, which is independent of plaintext $P$.
   - Because $P$ yields a high correlation ($|r| > 0.39$) with the measured traces, CTR mode is **empirically and definitively disproven**.
2. **Plaintext Statistical Structure:**
   - Analysis of all 10,000 plaintexts shows that each byte position $0 \dots 15$ has:
     - 256 unique values observed out of 256 possible.
     - Shannon entropy of $7.980 \dots 7.984$ bits (maximum 8.0 bits).
     - Mean value $\mu \approx 125.5 \dots 128.5$ and standard deviation $\sigma \approx 73.4 \dots 74.4$ (ideal uniform distribution $\mu=127.5, \sigma=73.9$).
     - No sequential counters or constant prefix/suffix bytes.
3. **Mode Conclusion:**
   - The cipher operates directly on the provided plaintext blocks. The encryption mode is either **Electronic Codebook (ECB)** (`AES_ECB_encrypt`) or **Cipher Block Chaining (CBC)** with a fixed/zero initialization vector.

---

## 4. Trace Acquisition, Windowing, and Alignment Analysis

### 4.1 Overview Trace vs. Attack Dataset Windowing
- `overview_trace.npy` contains 181,831 samples representing the complete transaction.
- Sliding normalized cross-correlation between the 10,000-trace dataset average and `overview_trace.npy` reveals an exact match starting at sample **10,000**:
  $$\rho(\text{mean\_trace}, \text{overview}[10000 : 25000]) = 0.995508$$
- This proves that `trace_set_10k.npy` is an exact 15,000-sample window cropped from offset 10,000 of the primary oscilloscope capture, isolating the pre-execution trigger and early rounds of the AES cipher.

### 4.2 Signal Amplitude and Preprocessing
- Sample values range from $-0.023050\,\text{V}$ to $+0.030472\,\text{V}$.
- Global mean amplitude is $0.000295\,\text{V}$ with standard deviation $0.006737\,\text{V}$.
- The zero-centered microvolt/millivolt range is characteristic of an AC-coupled oscilloscope channel or high-pass differential electromagnetic probe.

### 4.3 Trigger Synchronization and Alignment
- Cross-correlation analysis was conducted across randomly sampled traces ($i \in \{1, 5, 10, 50, 100, 500, 1000, 5000, 8000, 9999\}$) against trace 0.
- Detected lag shifts were strictly **0 samples** across all traces.
- Cross-correlation coefficients between traces exceeded $0.99$.
- **Conclusion:** The dataset is strictly trigger-aligned; no jitter correction or dynamic time warping (DTW) is required prior to correlation power analysis.

---

## 5. Explicit Metadata Classification Table

In accordance with scientific rigor and the explicit rule to never fabricate undocumented metadata:

| Parameter | Value / Status | Evidence / Source |
| :--- | :--- | :--- |
| **Microcontroller Architecture** | ARM Cortex-M0 | Project specification |
| **Specific MCU Model** | **UNKNOWN** | Not present in codebase or headers |
| **MCU Operating Frequency** | **UNKNOWN** | Not documented in acquisition logs |
| **Compiler & Version** | **UNKNOWN** | Build scripts use default gcc/avr-gcc; no target binary provided |
| **Compiler Optimization Level** | **UNKNOWN** | `-Os` in generic Makefile, but actual binary build flags unverified |
| **Oscilloscope Model** | **UNKNOWN** | Acquisition metadata not provided |
| **Sampling Rate ($F_s$)** | **UNKNOWN** | Not documented in files |
| **Probe Type (EM / Shunt)** | AC-coupled signal (EM or current probe) | Amplitude distribution ($\sim \pm 30\,\text{mV}$, zero mean) |
| **Trigger Alignment** | Pre-aligned / Synchronous | Lags = 0, $r > 0.99$ |
| **Cryptographic Algorithm** | AES-128 | `tiny-AES-c/aes.h` (`AES128 1`) and verified S-box CPA |
| **Cipher Mode** | ECB (or CBC with fixed/zero IV) | Direct dependency on $P$; CTR mode disproven |
| **Plaintext Count** | 10,000 | `plaintext_new.txt` |
| **Trace Count & Length** | 10,000 traces $\times$ 15,000 samples | `trace_set_10k.npy` |
| **Overview Trace Length** | 181,831 samples | `overview_trace.npy` |
| **Cropping Offset** | Sample 10,000 of Overview | Empirical cross-correlation $r = 0.9955$ |

---

## 6. Phase 1 Verification and Checkpoint

- Investigation script: `scripts/run_phase1_investigation.py`
- Result summary: `results/phase1_investigation_summary.json`
- Verification: All assertions derived directly from codebase inspection and statistical measurement.

