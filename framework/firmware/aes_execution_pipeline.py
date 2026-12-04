import numpy as np
from typing import Dict, Any, List
from framework.firmware.cortex_m0_emulator import CortexM0Emulator
from framework.models.aes import SBOX, COLUMN_MAJOR_BYTE_ORDER

class AESExecutionPipeline:
    """
    Executes ARM Cortex-M0 assembly modeling tiny-AES-c's AddRoundKey and SubBytes
    routines. Associates cryptographic intermediate states with executed instructions.
    
    IMPORTANT: Simulated leakage values generated here are cycle-level architectural
    estimates, distinctly labeled as simulated.
    """
    def __init__(self):
        self.emulator = CortexM0Emulator()
        self.sbox_table = SBOX

    def generate_cortex_m0_asm(self) -> str:
        """
        Generate Thumb assembly implementing AddRoundKey and column-major SubBytes.
        Memory layout:
          r0 = base address of state[4][4] (16 bytes)
          r3 = base address of RoundKey[16]
          r4 = base address of SBOX table (256 bytes)
        """
        asm_lines = []
        
        # 1. AddRoundKey: XOR 16 state bytes with round key bytes
        # tiny-AES-c: state[i][j] ^= RoundKey[i*4 + j]
        for b in range(16):
            asm_lines.append(f"ldrb r1, [r0, #{b}]")
            asm_lines.append(f"ldrb r2, [r3, #{b}]")
            asm_lines.append(f"eors r1, r2")
            asm_lines.append(f"strb r1, [r0, #{b}]")
            
        # 2. SubBytes: Column-Major substitution
        # tiny-AES-c: state[j][i] = sbox[state[j][i]]
        # COLUMN_MAJOR_BYTE_ORDER: 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15
        for col_idx, b in enumerate(COLUMN_MAJOR_BYTE_ORDER):
            asm_lines.append(f"ldrb r1, [r0, #{b}]")
            asm_lines.append(f"ldrb r2, [r4, r1]")
            asm_lines.append(f"strb r2, [r0, #{b}]")
            
        asm_lines.append("nop")
        return "\n".join(asm_lines)

    def run_trace_simulation(self, plaintext: np.ndarray, key: np.ndarray) -> Dict[str, Any]:
        """
        Simulate ARM Cortex-M0 execution for a single 16-byte plaintext and key.
        Returns full instruction trace, intermediate values, and simulated leakage vector.
        """
        asm_code = self.generate_cortex_m0_asm()
        
        state_addr = 0x20000000
        key_addr = 0x20000040
        sbox_addr = 0x20000100
        
        initial_regs = {
            "r0": state_addr,
            "r3": key_addr,
            "r4": sbox_addr
        }
        
        initial_mem = {
            state_addr: bytes(plaintext),
            key_addr: bytes(key),
            sbox_addr: bytes(self.sbox_table)
        }
        
        exec_log = self.emulator.run_assembly(
            asm_code=asm_code,
            initial_regs=initial_regs,
            initial_mem=initial_mem
        )
        
        # Extract simulated leakage arrays (labeled clearly as simulated)
        simulated_hw = [evt["simulated_total_hw"] for evt in exec_log]
        simulated_hd = [evt["simulated_total_hd"] for evt in exec_log]
        cycles = [evt["cumulative_cycle"] for evt in exec_log]
        
        return {
            "is_simulated": True,
            "total_instructions": len(exec_log),
            "total_cycles": self.emulator.total_cycles,
            "execution_log": exec_log,
            "simulated_trace_hw": np.array(simulated_hw, dtype=np.float32),
            "simulated_trace_hd": np.array(simulated_hd, dtype=np.float32),
            "simulated_cycle_trace": np.array(cycles, dtype=np.int32)
        }

