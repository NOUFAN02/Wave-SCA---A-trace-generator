# Technical Architecture Specification

**Project:** Instruction-Aware Statistical Power Leakage Analysis Framework for ARM Cortex-M0  
**Version:** 1.0.0  

---

## 1. Architectural Overview

The framework provides an end-to-end research prototype for analyzing, modeling, and predicting data-dependent power leakage in ARM Cortex-M0 firmware.

```
+-----------------------------------------------------------------------------------------+
|                                  FRAMEWORK ARCHITECTURE                                 |
+-----------------------------------------------------------------------------------------+
                                           |
    +--------------------------------------+--------------------------------------+
    |                                      |                                      |
    v                                      v                                      v
[1. FIRMWARE & EXECUTION]          [2. LEAKAGE MODELS]                    [3. CPA & STATISTICS]
- FirmwareInputModule              - LeakageModel (Base)                  - CPAEngine
- CortexM0Emulator (Unicorn/CS)    - SBoxOutputHW                         - StatisticalControls
- AESExecutionPipeline             - AddRoundKeyHW                        - PermutationNull
- ToolEvaluator                    - RegisterOverwriteHD                  - SelectionBiasCorrection
                                   - ConsecutiveByteHD                    - GroupConsistency
                                   - InstructionAwareModel
                                           |
                                           v
                                [4. WAVEFORM & SYNTHESIS]
                                - WaveformAnalyzer
                                - PredictedLeakageGenerator
                                - BipolarImpulseKernel
                                           |
                                           v
                                [5. EVALUATION & REPORTING]
                                - EvaluationEngine (RMSE/MAE/R^2)
                                - ReportingModule (CSV/JSON/Plots)
```

---

## 2. Component Specifications

### 2.1 Component A: Firmware Input Module
- **Module:** `framework/firmware/firmware_input.py`
- **Class:** `FirmwareInputModule`
- **Responsibilities:**
  - Parses assembly listings (`.s`, `.asm`) and C source files (`aes.c`).
  - Detects cryptographic primitives (`AddRoundKey`, `SubBytes`, S-box tables).
  - Validates architecture metadata against ARMv6-M constraints.

### 2.2 Component B: Execution Analysis Module
- **Module:** `framework/firmware/cortex_m0_emulator.py`, `aes_execution_pipeline.py`
- **Classes:** `CortexM0Emulator`, `AESExecutionPipeline`
- **Responsibilities:**
  - Emulates ARMv6-M Thumb instructions using Unicorn Engine.
  - Disassembles instructions using Capstone with detailed operand inspection.
  - Tracks register transitions ($HD(R_{\text{new}}, R_{\text{old}})$) and memory bus activity (`READ`/`WRITE`).
  - Implements Cortex-M0 cycle latency mapping from the ARMv6-M Technical Reference Manual.

### 2.3 Component C: Leakage Model Engine
- **Module:** `framework/models/leakage_models.py`, `instruction_leakage_model.py`
- **Classes:** `SBoxOutputHW`, `AddRoundKeyHW`, `RegisterOverwriteHD`, `ConsecutiveByteHD`, `InstructionAwareLeakageModel`
- **Responsibilities:**
  - Generates hypothesis matrix $\mathbf{H} \in \mathbb{R}^{N \times 256}$ across all 256 byte values.
  - Implements parametric instruction weighting combining baseline opcodes, bus Hamming weights, and switching distances.

### 2.4 Component D: Predicted Continuous Waveform Generator
- **Module:** `framework/waveform/leakage_generator.py`
- **Class:** `PredictedLeakageGenerator`
- **Responsibilities:**
  - Converts discrete instruction events into sample-level impulse sequences scaled by cycle counts ($31\,\text{samples/cycle}$).
  - Convolves impulse trains with the empirical bipolar RLC impulse kernel ($39$-sample resonance) to generate continuous physical-like power waveforms.

### 2.5 Component E & F: Measured Trace Analysis & Evaluation Engine
- **Module:** `framework/waveform/waveform_analyzer.py`, `framework/evaluation/evaluation_engine.py`, `framework/cpa/cpa_engine.py`
- **Classes:** `WaveformAnalyzer`, `EvaluationEngine`, `CPAEngine`, `StatisticalControls`
- **Responsibilities:**
  - Vectorized Pearson correlation with memory-mapped chunk streaming.
  - Goodness-of-fit metrics: Pearson $r$, MAE, RMSE, $R^2$.
  - Multi-group consistency and Monte Carlo null permutation controls.

### 2.6 Component G: Reporting Module
- **Module:** `framework/reporting/reporting_module.py`
- **Class:** `ReportingModule`
- **Responsibilities:**
  - Standardized CSV export of instruction execution logs and evaluation tables.
  - Generation of publication-grade figures (`.png`).
  - Structured JSON experimental summaries.

