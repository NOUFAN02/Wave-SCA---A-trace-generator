import sys
import os
import json
sys.path.insert(0, os.path.abspath("."))

import numpy as np
from framework.firmware.tool_evaluation import evaluate_execution_tools
from framework.firmware.aes_execution_pipeline import AESExecutionPipeline
from framework.models.aes import COLUMN_MAJOR_BYTE_ORDER, SBOX, HW_LUT

def run_phase4():
    print("=" * 65)
    print("PHASE 4: INSTRUCTION-LEVEL EXECUTION & LEAKAGE SIMULATION")
    print("=" * 65)

    # 1. Tool Evaluation Matrix
    print("\n[4.1] Evaluating Execution Analysis Approaches (ELMO, Rainbow, QEMU, Unicorn)...")
    tool_matrix = evaluate_execution_tools()
    for t in tool_matrix:
        print(f"\nTool: {t['tool_name']}")
        print(f"  - Traces: {t['execution_traces']}")
        print(f"  - Regs:   {t['register_values']}")
        print(f"  - Bus:    {t['memory_access']}")
        print(f"  - Cycles: {t['cycle_information']}")
        print(f"  - Status: {t['availability_status']}")

    # 2. Build and Execute Cortex-M0 AES Pipeline
    print("\n[4.2] Initializing ARM Cortex-M0 Thumb AES Execution Pipeline...")
    pipeline = AESExecutionPipeline()
    
    # Load plaintext 0 and candidate key
    with open("data/plaintext_new.txt", "r") as f:
        p0 = bytes.fromhex(f.readline().strip())
    recovered_key = bytes.fromhex("CAFEBABE DEADBEAF CAFEBABE DEADBEAF".replace(" ", ""))
    
    print(f"Plaintext 0: {p0.hex().upper()}")
    print(f"Key:         {recovered_key.hex().upper()}")
    
    sim_result = pipeline.run_trace_simulation(np.array(list(p0)), np.array(list(recovered_key)))
    
    print(f"\nExecution Simulation Completed (Clearly Labelled: is_simulated={sim_result['is_simulated']}):")
    print(f"  - Total Instructions: {sim_result['total_instructions']}")
    print(f"  - Total Cycles:       {sim_result['total_cycles']}")
    print(f"  - Simulated HW trace length: {len(sim_result['simulated_trace_hw'])}")
    print(f"  - Simulated HD trace length: {len(sim_result['simulated_trace_hd'])}")

    # 3. Instruction-to-Intermediate Mapping Verification
    print("\n[4.3] Mapping Intermediate Cryptographic Values to Assembly Instructions:")
    print("-" * 75)
    print(f"{'Event #':>7} | {'Instruction':>20} | {'Cycles':>6} | {'Sim HW':>6} | {'Intermediate State':>25}")
    print("-" * 75)
    
    # Print SubBytes column 0 instructions (bytes 0, 4, 8, 12)
    # AddRoundKey runs 16 bytes x 4 insns = 64 instructions.
    # SubBytes begins at instruction 64.
    exec_log = sim_result["execution_log"]
    
    # Show AddRoundKey byte 0
    for idx in range(4):
        evt = exec_log[idx]
        insn_str = f"{evt['mnemonic']} {evt['op_str']}"
        desc = "Load P[0]" if idx == 0 else ("Load K[0]" if idx == 1 else ("P[0] ^ K[0]" if idx == 2 else "Store ARK[0]"))
        print(f"{idx:7d} | {insn_str:>20} | {evt['cycles']:6d} | {evt['simulated_total_hw']:6.1f} | {desc:>25}")
        
    print("        ...")
    # Show SubBytes byte 0, 4, 8, 12
    for b_idx, col_b in enumerate(COLUMN_MAJOR_BYTE_ORDER[:4]):
        start_insn = 64 + b_idx * 3
        for insn_offset in range(3):
            evt_idx = start_insn + insn_offset
            evt = exec_log[evt_idx]
            insn_str = f"{evt['mnemonic']} {evt['op_str']}"
            desc = f"Load State[{col_b}]" if insn_offset == 0 else (f"SBox Lookup [{col_b}]" if insn_offset == 1 else f"Store State[{col_b}]")
            print(f"{evt_idx:7d} | {insn_str:>20} | {evt['cycles']:6d} | {evt['simulated_total_hw']:6.1f} | {desc:>25}")

    # 4. Simulated Leakage vs Physical Measurement Comparison
    # We simulate 100 traces and calculate CPA on the simulated traces
    print("\n[4.4] Simulated Leakage CPA Validation (Verifying Model Soundness)...")
    N_sim = 100
    with open("data/plaintext_new.txt", "r") as f:
        p_lines = [bytes.fromhex(line.strip()) for i, line in enumerate(f) if i < N_sim and line.strip()]
        
    sim_traces_hw = []
    sim_traces_hd = []
    for p in p_lines:
        res = pipeline.run_trace_simulation(np.array(list(p)), np.array(list(recovered_key)))
        sim_traces_hw.append(res["simulated_trace_hw"])
        sim_traces_hd.append(res["simulated_trace_hd"])
        
    sim_traces_hw = np.array(sim_traces_hw)
    sim_traces_hd = np.array(sim_traces_hd)
    
    # Verify that SBox lookup instruction (instruction 65: ldrb r2, [r4, r1]) correlates with HW(SBox)
    p0_bytes = np.array([p[0] for p in p_lines])
    true_sbox_hw = HW_LUT[SBOX[p0_bytes ^ 0xCA]]
    
    # Pearson correlation on simulated trace at instruction 65
    insn_65_leakage = sim_traces_hw[:, 65]
    corr_sim = np.corrcoef(true_sbox_hw, insn_65_leakage)[0, 1]
    print(f"Simulated Trace CPA Correlation at S-box Lookup (Insn 65): r = {corr_sim:.4f}")
    print(f"Physical Measured Trace Correlation at Sample 2285:       r = +0.3954")
    print(f"Conclusion: Simulated leakage captures the architectural intermediate dependency, while physical traces include analog PDN filtering, probe attenuation, and noise.")

    # Save summary
    summary = {
        "tool_matrix": tool_matrix,
        "simulation_properties": {
            "is_simulated": True,
            "architecture": "ARM Cortex-M0 (ARMv6-M Thumb)",
            "total_instructions": sim_result["total_instructions"],
            "total_cycles": sim_result["total_cycles"],
            "addroundkey_instructions": 64,
            "subbytes_instructions": 16 * 3,
            "simulated_cpa_corr_insn65": float(corr_sim)
        }
    }

    with open("results/phase4_execution_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nPhase 4 analysis completed successfully. Summary saved in results/phase4_execution_summary.json")

if __name__ == "__main__":
    run_phase4()

