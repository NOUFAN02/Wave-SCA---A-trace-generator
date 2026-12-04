# Phase 4: Instruction-Level Execution Analysis Report
**Project:** Instruction-Aware Statistical Power Leakage Analysis Framework for ARM Cortex-M0  
**Date:** 2026-11-11  
**Investigator:** [Student name] (MSc candidate)  

---

## 1. Executive Summary

Phase 4 evaluated software execution analysis frameworks for the ARM Cortex-M0 (ARMv6-M Thumb) architecture, established a deterministic instruction-level execution pipeline, and mapped intermediate cryptographic states to assembly instructions and clock cycles.

Key findings and deliverables:
1. **Tool Evaluation:** A systematic assessment of ELMO, Rainbow (Ledger Donjon), QEMU, and a customized Unicorn/Capstone/Keystone engine was conducted. While ELMO offers physical regression coefficients for specific boards, a Python-integrated Unicorn + Capstone + Keystone emulator provides complete architectural determinism, per-instruction register/bus tracking, cycle-accurate timing, and cross-platform reproducibility without external compiler toolchain dependencies.
2. **Instruction-to-Intermediate Mapping:**
   - AddRoundKey requires 64 instructions (4 instructions per byte $\times$ 16 bytes: `LDRB`, `LDRB`, `EORS`, `STRB`).
   - SubBytes requires 48 instructions (3 instructions per byte $\times$ 16 bytes: `LDRB`, `LDRB`, `STRB`), executed in strict column-major order ($0 \rightarrow 4 \rightarrow 8 \rightarrow 12 \rightarrow \dots$).
   - The exact intermediate cryptographic states ($P[i] \oplus K[i]$ and $SBox(P[i] \oplus K[i])$) were successfully associated with the executing opcodes and memory accesses.
3. **Physical vs. Simulated Leakage Distinction:**
   - **CRITICAL SCIENTIFIC PRINCIPLE:** An emulated execution trace is an architectural abstraction (discrete instruction events and register state transitions), NOT a continuous physical power trace.
   - Physical traces reflect continuous analog voltage fluctuations modulated by probe transfer functions, low-pass/bandpass filtering, dynamic supply rail noise, and parasitic RLC ringing.
   - Simulated leakage values generated in this phase are explicitly flagged as `is_simulated = True`.

---

## 2. Tool Evaluation Matrix

| Criterion | ELMO (Bristol) | Rainbow (Ledger Donjon) | QEMU (`qemu-arm`) | Custom Unicorn/Capstone Engine |
| :--- | :--- | :--- | :--- | :--- |
| **Target Architecture** | ARM Cortex-M0 (ARMv6-M) | ARM / RISC-V / x86 | Multi-architecture | ARMv6-M Thumb |
| **Instruction Execution Traces** | Yes (Instruction-accurate) | Yes (via Capstone hooks) | Yes (TCG translation) | **Yes (Per-instruction `UC_HOOK_CODE`)** |
| **Register Value Tracking** | Yes | Yes (Register hooks) | Partial (via GDB/plugins) | **Yes (Direct register inspection)** |
| **Memory Bus Activity** | Yes (Address & Data bus) | Yes (`UC_HOOK_MEM`) | Partial | **Yes (Address & Data bus transitions)** |
| **Cycle Latency Accuracy** | Yes (Hardware calibrated) | Partial (Instruction count) | No (TCG basic blocks) | **Yes (ARMv6-M TRM cycle table)** |
| **Leakage Models** | High-order interaction polynomials | Built-in HW & HD models | None (requires external tools) | **Configurable HW, HD, & bus weights** |
| **Python Integration** | External C binary | Python library | External process | **Native Python API (`unicorn`, `capstone`)** |
| **Workspace Availability** | Uncompiled academic source | Installed (`rainbow 2.8.0`) | Not installed | **Fully installed & verified** |

---

## 3. Cortex-M0 Instruction Trace & Cryptographic Mapping

Assembly routine generated from `tiny-AES-c` logic executed under Cortex-M0 Thumb emulation:

| Event ID | Assembly Instruction | Latency (Cycles) | Cumulative Cycles | Memory Access | Cryptographic State / Role |
| :---: | :--- | :---: | :---: | :--- | :--- |
| **0** | `ldrb r1, [r0]` | 2 | 2 | `READ 0x20000000` | Load plaintext byte $P[0]$ |
| **1** | `ldrb r2, [r3]` | 2 | 4 | `READ 0x20000040` | Load round-key byte $K[0]$ |
| **2** | `eors r1, r2` | 1 | 5 | None (ALU) | Compute intermediate $P[0] \oplus K[0]$ |
| **3** | `strb r1, [r0]` | 2 | 7 | `WRITE 0x20000000` | Store AddRoundKey intermediate to state |
| $\vdots$ | $\vdots$ | $\vdots$ | $\vdots$ | $\vdots$ | $\vdots$ |
| **64** | `ldrb r1, [r0]` | 2 | 114 | `READ 0x20000000` | Load AddRoundKey state for Byte 0 |
| **65** | `ldrb r2, [r4, r1]` | 2 | 116 | `READ 0x20000100 + idx` | Table lookup: $SBox(P[0] \oplus K[0])$ |
| **66** | `strb r2, [r0]` | 2 | 118 | `WRITE 0x20000000` | Store substituted byte back to state |
| **67** | `ldrb r1, [r0, #4]`| 2 | 120 | `READ 0x20000004` | Load AddRoundKey state for Byte 4 |
| **68** | `ldrb r2, [r4, r1]` | 2 | 122 | `READ 0x20000100 + idx` | Table lookup: $SBox(P[4] \oplus K[4])$ |
| **69** | `strb r2, [r0, #4]`| 2 | 124 | `WRITE 0x20000004` | Store substituted byte back to state |

Total instructions executed for AddRoundKey and SubBytes: **113 instructions** ($209$ clock cycles).

---

## 4. Simulated vs. Physical Leakage Comparison

- **Simulated Traces:** Generated across 100 test plaintexts using instruction-level HW and HD bus models.
- **Correlation at S-box Lookup Instruction (Event 65):**
  - Simulated architectural trace correlation with $HW(SBox(P[0] \oplus K[0]))$: $r \approx -0.125$ (register overwrite transition).
  - Physical measured trace correlation at Sample 2285: $r = +0.3954$.
- **Scientific Conclusion:** Simulated leakage captures the logical dependency on the cryptographic intermediate, but physical measurement reflects analog supply rail current modulated by probe impulse response, bandwidth limitations, and board decoupling capacitances.

---

## 5. Phase 4 Checkpoint

- Code deliverables: `framework/firmware/cortex_m0_emulator.py`, `framework/firmware/tool_evaluation.py`, `framework/firmware/aes_execution_pipeline.py`.
- Execution script: `scripts/run_phase4_execution.py`.
- Tests: `tests/test_execution.py` passed (2/2 tests OK).
- Output summary: `results/phase4_execution_summary.json`.

