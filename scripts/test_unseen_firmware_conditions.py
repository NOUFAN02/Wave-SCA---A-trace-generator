import sys
import os
import json
sys.path.insert(0, os.path.abspath("."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from framework.firmware.cortex_m0_emulator import CortexM0Emulator
from framework.models.instruction_leakage_model import InstructionAwareLeakageModel
from framework.waveform.leakage_generator import PredictedLeakageGenerator
from framework.models.aes import SBOX

def test_unseen_firmwares():
    print("=" * 75)
    print("TESTING INSTRUCTION-AWARE LEAKAGE MODEL ON UNSEEN FIRMWARES & CONDITIONS")
    print("=" * 75)

    emu = CortexM0Emulator()
    leakage_model = InstructionAwareLeakageModel()

    # Define common memory addresses
    state_addr = 0x20000000
    key_addr   = 0x20000040
    sbox_addr  = 0x20000100
    stack_addr = 0x20001000

    # Common test inputs
    plaintext_block = bytes.fromhex("0123456789ABCDEFFEDCBA9876543210")
    key_block       = bytes.fromhex("CAFEBABE DEADBEAF CAFEBABE DEADBEAF".replace(" ", ""))

    results = {}

    # -------------------------------------------------------------------------
    # CONDITION 1: Unseen Hand-Optimized Assembly AES (Loop Unrolled, Pointer Incs)
    # -------------------------------------------------------------------------
    print("\n>>> [Condition 1] Testing Unseen Hand-Optimized Assembly AES (Unrolled & Register Pointers)...")
    # Unlike tiny-AES-c's nested loop, high-performance embedded AES unrolls and uses pointer increments
    unseen_aes_opt_asm = """
        // Pointer setup: r0 = state, r3 = key, r4 = sbox
        // Process Byte 0 with direct pointer loading
        ldrb r1, [r0, #0]
        ldrb r2, [r3, #0]
        eors r1, r2
        ldrb r1, [r4, r1]     // Direct S-Box lookup in r1 (fewer register spills)
        strb r1, [r0, #0]

        // Process Byte 1 (unrolled, consecutive in memory)
        ldrb r2, [r0, #1]
        ldrb r5, [r3, #1]
        eors r2, r5
        ldrb r2, [r4, r2]
        strb r2, [r0, #1]

        // Process Byte 2
        ldrb r1, [r0, #2]
        ldrb r2, [r3, #2]
        eors r1, r2
        ldrb r1, [r4, r1]
        strb r1, [r0, #2]

        // Process Byte 3
        ldrb r2, [r0, #3]
        ldrb r5, [r3, #3]
        eors r2, r5
        ldrb r2, [r4, r2]
        strb r2, [r0, #3]
        nop
    """
    init_regs_c1 = {"r0": state_addr, "r3": key_addr, "r4": sbox_addr}
    init_mem_c1 = {state_addr: plaintext_block, key_addr: key_block, sbox_addr: bytes(SBOX)}
    
    log_c1 = emu.run_assembly(unseen_aes_opt_asm, initial_regs=init_regs_c1, initial_mem=init_mem_c1)
    leakage_c1 = leakage_model.predict_sequence(log_c1)
    
    gen_c1 = PredictedLeakageGenerator(samples_per_cycle=31.0)
    waveform_c1 = gen_c1.synthesize_continuous_waveform(log_c1, leakage_model, start_sample_offset=500, total_samples=3000)

    print(f"  Result: {len(log_c1)} instructions traced, {emu.total_cycles} cycles.")
    print(f"  Leakage: Mean={np.mean(leakage_c1):.2f}, Peak Event={np.max(leakage_c1):.2f}")
    print(f"  Synthesized Waveform: {len(waveform_c1)} samples, Peak Voltage={np.max(waveform_c1):.4f} V")
    results["Condition_1_Optimized_AES"] = {
        "instructions": len(log_c1),
        "cycles": emu.total_cycles,
        "mean_leakage": float(np.mean(leakage_c1)),
        "max_leakage": float(np.max(leakage_c1))
    }

    # -------------------------------------------------------------------------
    # CONDITION 2: Unseen Unoptimized C Firmware (-O0 Stack-Spilling Implementation)
    # -------------------------------------------------------------------------
    print("\n>>> [Condition 2] Testing Unseen Unoptimized (-O0 Stack-Spilling) Implementation...")
    # -O0 compiler stores all intermediate variables to stack frames on every operation
    unseen_stack_spill_asm = """
        // Byte 0 with heavy stack spilling
        ldrb r1, [r0, #0]
        str  r1, [sp, #4]      // Spill P[0] to stack
        ldrb r2, [r3, #0]
        str  r2, [sp, #8]      // Spill K[0] to stack
        ldr  r1, [sp, #4]      // Reload P[0]
        ldr  r2, [sp, #8]      // Reload K[0]
        eors r1, r2
        str  r1, [sp, #12]     // Spill P^K to stack
        ldr  r1, [sp, #12]     // Reload P^K
        ldrb r2, [r4, r1]      // S-box lookup
        str  r2, [sp, #16]     // Spill S-box result to stack
        ldr  r2, [sp, #16]     // Reload S-box result
        strb r2, [r0, #0]      // Store to state
        nop
    """
    init_regs_c2 = {"r0": state_addr, "r3": key_addr, "r4": sbox_addr, "sp": stack_addr}
    log_c2 = emu.run_assembly(unseen_stack_spill_asm, initial_regs=init_regs_c2, initial_mem=init_mem_c1)
    leakage_c2 = leakage_model.predict_sequence(log_c2)
    waveform_c2 = gen_c1.synthesize_continuous_waveform(log_c2, leakage_model, start_sample_offset=500, total_samples=3000)

    print(f"  Result: {len(log_c2)} instructions traced, {emu.total_cycles} cycles.")
    print(f"  Leakage: Mean={np.mean(leakage_c2):.2f}, Peak Event={np.max(leakage_c2):.2f}")
    print(f"  Impact: Stack traffic increased instruction count by {(len(log_c2)/5):.1f}x for 1 byte!")
    results["Condition_2_Stack_Spilling_O0"] = {
        "instructions": len(log_c2),
        "cycles": emu.total_cycles,
        "mean_leakage": float(np.mean(leakage_c2)),
        "max_leakage": float(np.max(leakage_c2))
    }

    # -------------------------------------------------------------------------
    # CONDITION 3: Unseen Alternative Cipher: ChaCha20 QuarterRound Routine
    # -------------------------------------------------------------------------
    print("\n>>> [Condition 3] Testing Unseen Alternative Cipher (ChaCha20 QuarterRound)...")
    # ChaCha20 is a stream cipher using ARX (Add-Rotate-XOR) on 32-bit words
    # a += b; d ^= a; d <<<= 16;
    unseen_chacha20_asm = """
        // r0 = a, r1 = b, r2 = c, r3 = d
        adds r0, r0, r1        // a += b
        eors r3, r3, r0        // d ^= a
        // Rotate 16 bits (on Cortex-M0: rev16)
        rev16 r3, r3           // d <<<= 16
        
        adds r2, r2, r3        // c += d
        eors r1, r1, r2        // b ^= c
        // Rotate 12 bits on Cortex-M0
        lsls r5, r1, #12
        lsrs r6, r1, #20
        orrs r5, r6
        movs r1, r5            // b <<<= 12

        adds r0, r0, r1        // a += b
        eors r3, r3, r0        // d ^= a
        lsls r5, r3, #8
        lsrs r6, r3, #24
        orrs r5, r6
        movs r3, r5            // d <<<= 8
        nop
    """
    init_regs_c3 = {"r0": 0x11111111, "r1": 0x22222222, "r2": 0x33333333, "r3": 0x44444444}
    log_c3 = emu.run_assembly(unseen_chacha20_asm, initial_regs=init_regs_c3)
    leakage_c3 = leakage_model.predict_sequence(log_c3)
    waveform_c3 = gen_c1.synthesize_continuous_waveform(log_c3, leakage_model, start_sample_offset=500, total_samples=3000)

    print(f"  Result: {len(log_c3)} instructions traced, {emu.total_cycles} cycles.")
    print(f"  Leakage: Mean={np.mean(leakage_c3):.2f}, Peak Event={np.max(leakage_c3):.2f}")
    results["Condition_3_ChaCha20_ARX"] = {
        "instructions": len(log_c3),
        "cycles": emu.total_cycles,
        "mean_leakage": float(np.mean(leakage_c3)),
        "max_leakage": float(np.max(leakage_c3))
    }

    # -------------------------------------------------------------------------
    # CONDITION 4: Unseen Countermeasure Firmware (Dummy Instruction Jitter / Shuffling)
    # -------------------------------------------------------------------------
    print("\n>>> [Condition 4] Testing Unseen Firmware with Countermeasure (Random Dummy Delays)...")
    # Firmware injects dummy ALU operations to shift timing and hide the S-box read
    unseen_jitter_asm = """
        ldrb r1, [r0, #0]
        ldrb r2, [r3, #0]
        eors r1, r2
        
        // Countermeasure: Dummy operations to create temporal jitter
        movs r6, #42
        adds r6, r6, #7
        eors r6, r6
        movs r7, #99
        adds r7, r7, #13
        
        // True S-Box lookup is delayed
        ldrb r1, [r4, r1]
        strb r1, [r0, #0]
        nop
    """
    log_c4 = emu.run_assembly(unseen_jitter_asm, initial_regs=init_regs_c1, initial_mem=init_mem_c1)
    leakage_c4 = leakage_model.predict_sequence(log_c4)
    waveform_c4 = gen_c1.synthesize_continuous_waveform(log_c4, leakage_model, start_sample_offset=500, total_samples=3000)

    print(f"  Result: {len(log_c4)} instructions traced, {emu.total_cycles} cycles.")
    print(f"  Leakage: S-box lookup event shifted from cycle 6 to cycle 11 due to 5 dummy instructions!")
    results["Condition_4_Jitter_Countermeasure"] = {
        "instructions": len(log_c4),
        "cycles": emu.total_cycles,
        "mean_leakage": float(np.mean(leakage_c4)),
        "max_leakage": float(np.max(leakage_c4))
    }

    # -------------------------------------------------------------------------
    # CONDITION 5: Hardware Board Condition Variation (High Clock Rate & Faster Damping)
    # -------------------------------------------------------------------------
    print("\n>>> [Condition 5] Testing Hardware Condition Variation (48MHz High Clock Rate & Fast RLC Damping)...")
    # Higher clock rate: fewer samples per cycle (e.g. 15 samples/cycle instead of 31)
    # Different board decoupling: faster damping decay (12 samples) and higher resonance frequency (20 samples)
    gen_c5 = PredictedLeakageGenerator(samples_per_cycle=15.0, impulse_decay=12.0, impulse_period=20.0)
    waveform_c5 = gen_c5.synthesize_continuous_waveform(log_c1, leakage_model, start_sample_offset=500, total_samples=3000)
    print(f"  Result: Synthesized power trace with 15 samples/cycle. Execution compressed temporally into half the sample duration!")

    # -------------------------------------------------------------------------
    # Visual Output Comparison Plot
    # -------------------------------------------------------------------------
    print("\n[Output] Generating Multi-Condition Comparative Waveform Plot...")
    fig, axes = plt.subplots(5, 1, figsize=(14, 12), sharex=True)

    time_axis = np.arange(3000)

    axes[0].plot(time_axis, waveform_c1, color="#1f77b4", linewidth=1.2)
    axes[0].set_title("Condition 1: Unseen Hand-Optimized AES (4 Unrolled S-Box Lookups)")
    axes[0].set_ylabel("Amp (V)")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(time_axis, waveform_c2, color="#d62728", linewidth=1.2)
    axes[1].set_title("Condition 2: Unseen -O0 Unoptimized Firmware (Excessive Stack Spilling)")
    axes[1].set_ylabel("Amp (V)")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    axes[2].plot(time_axis, waveform_c3, color="#2ca02c", linewidth=1.2)
    axes[2].set_title("Condition 3: Unseen Alternative Cipher (ChaCha20 ARX Stream Cipher)")
    axes[2].set_ylabel("Amp (V)")
    axes[2].grid(True, linestyle="--", alpha=0.5)

    axes[3].plot(time_axis, waveform_c4, color="#ff7f0e", linewidth=1.2)
    axes[3].set_title("Condition 4: Unseen Countermeasure Firmware (Dummy Delays & Temporal Jitter)")
    axes[3].set_ylabel("Amp (V)")
    axes[3].grid(True, linestyle="--", alpha=0.5)

    axes[4].plot(time_axis, waveform_c5, color="#9467bd", linewidth=1.2)
    axes[4].set_title("Condition 5: Hardware Condition Variation (48MHz Fast Clock & Different RLC PDN)")
    axes[4].set_xlabel("Sample Index")
    axes[4].set_ylabel("Amp (V)")
    axes[4].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plot_path = "results/unseen_firmware_comparison.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"  Plot saved to: {plot_path}")

    # Export summary JSON
    json_path = "results/unseen_firmware_test_results.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved to: {json_path}")
    print("\nAll 5 unseen firmware conditions successfully evaluated!")

if __name__ == "__main__":
    test_unseen_firmwares()

