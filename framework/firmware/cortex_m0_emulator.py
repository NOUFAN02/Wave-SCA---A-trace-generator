import unicorn
from unicorn.arm_const import *
import capstone
import keystone
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from framework.models.aes import HW_LUT

# ARM Cortex-M0 instruction timing (Cortex-M0 Technical Reference Manual, Table 3-1),
# zero-wait-state memory, single-cycle multiplier. N = number of registers transferred.
#   ALU / MOV / CMP / MULS ............ 1
#   LDR*/STR* (single) ................ 2
#   LDM / STM / PUSH / POP ............ 1 + N      (POP {.., PC}: 4 + N)
#   B (unconditional) ................. 3
#   B<cond> ........................... 3 taken, 1 not taken
#   BL ................................ 4
#   BX / BLX .......................... 3
#   MOV/ADD with PC as destination .... 3
CONDITIONAL_BRANCHES = {
    "beq", "bne", "bcs", "bhs", "bcc", "blo", "bmi", "bpl", "bvs", "bvc",
    "bhi", "bls", "bge", "blt", "bgt", "ble",
}
SINGLE_LOAD_STORE = {"ldr", "ldrb", "ldrh", "ldrsb", "ldrsh", "str", "strb", "strh"}
MULTI_LOAD_STORE = {"ldm", "ldmia", "ldmfd", "stm", "stmia", "stmea"}

# Kept for backward compatibility (simple lookup used by older code / reports).
CORTEX_M0_CYCLE_LATENCY = {
    "movs": 1, "adds": 1, "subs": 1, "eors": 1, "ands": 1,
    "bics": 1, "orrs": 1, "asrs": 1, "lsls": 1, "lsrs": 1,
    "cmp": 1, "cmn": 1, "tst": 1, "nop": 1,
    "ldrb": 2, "ldrh": 2, "ldr": 2,
    "strb": 2, "strh": 2, "str": 2,
    "b": 3, "beq": 3, "bne": 3, "bx": 3, "bl": 4
}

ARM_REG_MAP = {
    "r0": UC_ARM_REG_R0, "r1": UC_ARM_REG_R1, "r2": UC_ARM_REG_R2,
    "r3": UC_ARM_REG_R3, "r4": UC_ARM_REG_R4, "r5": UC_ARM_REG_R5,
    "r6": UC_ARM_REG_R6, "r7": UC_ARM_REG_R7, "r8": UC_ARM_REG_R8,
    "r9": UC_ARM_REG_R9, "r10": UC_ARM_REG_R10, "r11": UC_ARM_REG_R11,
    "r12": UC_ARM_REG_R12, "sp": UC_ARM_REG_SP, "lr": UC_ARM_REG_LR,
}
_GPR_IDS = [ARM_REG_MAP[f"r{r}"] for r in range(13)]


def hw32(value: int) -> int:
    """Hamming weight of a 32-bit value."""
    v = value & 0xFFFFFFFF
    return int(HW_LUT[v & 0xFF] + HW_LUT[(v >> 8) & 0xFF] +
               HW_LUT[(v >> 16) & 0xFF] + HW_LUT[(v >> 24) & 0xFF])


def cortex_m0_cycles(mnemonic: str, op_str: str, n_reg_operands: int, branch_taken: bool) -> int:
    """Cycle count of one executed Cortex-M0 instruction (see table above)."""
    m = mnemonic.split(".")[0]
    if m in SINGLE_LOAD_STORE:
        return 2
    if m == "push":
        return 1 + n_reg_operands
    if m == "pop":
        return 1 + n_reg_operands + (3 if "pc" in op_str else 0)
    if m in MULTI_LOAD_STORE:
        return 1 + max(n_reg_operands - 1, 0)  # first operand is the base register
    if m == "bl":
        return 4
    if m in ("bx", "blx"):
        return 3
    if m == "b":
        return 3
    if m in CONDITIONAL_BRANCHES:
        return 3 if branch_taken else 1
    if m in ("mov", "add") and op_str.replace(" ", "").startswith("pc,"):
        return 3
    return 1


class CortexM0Emulator:
    """
    Deterministic ARM Cortex-M0 (ARMv6-M Thumb) Execution and Leakage Emulator.
    Simulates instruction execution, register updates, memory bus activity,
    cycle counts, and multi-component leakage models.

    Two entry points:
      - run_assembly(): assemble and run a hand-written Thumb snippet.
      - execute():      run code already loaded into a Unicorn instance (e.g. a compiled
                        firmware image, see framework.firmware.firmware_aes_pipeline).

    IMPORTANT: Simulated leakage values represent mathematical / architectural estimates
    derived from instruction-level emulation. They are NOT physical power measurements.
    """
    def __init__(self):
        self.ks = keystone.Ks(keystone.KS_ARCH_ARM, keystone.KS_MODE_THUMB)
        self.cs = capstone.Cs(capstone.CS_ARCH_ARM, capstone.CS_MODE_THUMB | capstone.CS_MODE_MCLASS)
        self.cs.detail = True
        self._disasm_cache: Dict[Tuple[int, bytes], Tuple[str, str, int]] = {}

        self.code_base = 0x1000
        self.ram_base = 0x20000000
        self.ram_size = 0x10000 # 64KB

        # State tracking
        self.reg_history = {r: 0 for r in range(13)}
        self.last_mem_addr = 0
        self.last_mem_data = 0
        self.total_cycles = 0
        self.execution_log: List[Dict[str, Any]] = []

    def assemble(self, asm_code: str) -> bytes:
        bytecode, count = self.ks.asm(asm_code)
        return bytes(bytecode)

    def _decode(self, address: int, code_bytes: bytes) -> Optional[Tuple[str, str, int]]:
        """Disassemble one instruction -> (mnemonic, op_str, n_register_operands), cached."""
        key = (address, code_bytes)
        hit = self._disasm_cache.get(key)
        if hit is not None:
            return hit
        insns = list(self.cs.disasm(code_bytes, address, 1))
        if not insns:
            return None
        insn = insns[0]
        n_regs = sum(1 for op in insn.operands if op.type == capstone.arm.ARM_OP_REG)
        decoded = (insn.mnemonic.lower(), insn.op_str, n_regs)
        self._disasm_cache[key] = decoded
        return decoded

    def run_assembly(
        self,
        asm_code: str,
        initial_regs: Optional[Dict[str, int]] = None,
        initial_mem: Optional[Dict[int, bytes]] = None
    ) -> List[Dict[str, Any]]:
        """Execute assembly code and generate simulated instruction-level execution trace."""
        bytecode = self.assemble(asm_code)

        uc = unicorn.Uc(unicorn.UC_ARCH_ARM, unicorn.UC_MODE_THUMB)
        uc.mem_map(self.code_base, 0x4000)
        uc.mem_map(self.ram_base, self.ram_size)
        uc.mem_write(self.code_base, bytecode)

        if initial_mem:
            for addr, data in initial_mem.items():
                uc.mem_write(addr, data)

        return self.execute(uc, self.code_base, self.code_base + len(bytecode), initial_regs)

    def execute(
        self,
        uc: "unicorn.Uc",
        start_addr: int,
        stop_addr: int,
        initial_regs: Optional[Dict[str, int]] = None,
        record: bool = True,
        max_instructions: int = 0,
    ) -> List[Dict[str, Any]]:
        """
        Run code already mapped in `uc` from start_addr until PC == stop_addr.
        When record=True, returns the per-instruction execution log (cycle-accurate
        Cortex-M0 timing, register transitions, memory bus events, leakage features).
        """
        if initial_regs:
            for rname, val in initial_regs.items():
                reg_id = ARM_REG_MAP.get(rname.lower())
                if reg_id is not None:
                    uc.reg_write(reg_id, val)

        self.reg_history = {r: uc.reg_read(_GPR_IDS[r]) for r in range(13)}
        self.last_mem_addr = 0
        self.last_mem_data = 0
        self.total_cycles = 0
        self.execution_log = []

        if not record:
            uc.emu_start(start_addr | 1, stop_addr, count=max_instructions)
            return []

        current_mem_events = []

        def hook_mem(uc_inst, access, address, size, value, user_data):
            val = value if access == unicorn.UC_MEM_WRITE else int.from_bytes(uc_inst.mem_read(address, size), "little")
            current_mem_events.append({
                "access": "WRITE" if access == unicorn.UC_MEM_WRITE else "READ",
                "address": address,
                "size": size,
                "value": val
            })

        # Unicorn fires the code hook BEFORE an instruction executes, but its memory
        # accesses and register changes happen DURING/AFTER it. Each instruction is held
        # as "pending" and finalised at the next code hook, once its effects - and the
        # address of the next instruction (needed for branch-taken timing) - are known.
        pending = {}

        def finalize_pending(post_regs, next_addr):
            if not pending:
                return
            pre_regs = pending["pre_regs"]

            branch_taken = next_addr != pending["address"] + pending["size"]
            cycles = cortex_m0_cycles(pending["mnemonic"], pending["op_str"],
                                      pending["n_regs"], branch_taken)
            start_cycle = self.total_cycles
            self.total_cycles += cycles

            # Registers this instruction changed (pre -> post)
            reg_transitions = {}
            for r in range(13):
                if post_regs[r] != pre_regs[r]:
                    diff = post_regs[r] ^ pre_regs[r]
                    reg_transitions[f"r{r}"] = {
                        "old": pre_regs[r],
                        "new": post_regs[r],
                        "hd": hw32(diff)
                    }

            # Memory events caused by THIS instruction
            mem_evts = list(current_mem_events)
            current_mem_events.clear()

            mem_data_hw = 0
            mem_data_hd = 0
            mem_addr_hd = 0
            for me in mem_evts:
                # Keep the full access width (byte / halfword / word).
                width_mask = (1 << (8 * me["size"])) - 1
                val = me["value"] & width_mask
                addr = me["address"]
                mem_data_hw += hw32(val)
                mem_data_hd += hw32(val ^ self.last_mem_data)
                mem_addr_hd += hw32(addr ^ self.last_mem_addr)  # full 32-bit address bus
                self.last_mem_data = val
                self.last_mem_addr = addr

            reg_hd_sum = sum(info["hd"] for info in reg_transitions.values())
            op_hw = sum(HW_LUT[b] for b in pending["code_bytes"])

            # HW leakage = memory data HW + HW of the values this instruction wrote to registers.
            written_regs_hw = sum(hw32(info["new"]) for info in reg_transitions.values())
            simulated_hw_leakage = float(mem_data_hw + written_regs_hw)
            simulated_hd_leakage = float(mem_data_hd + reg_hd_sum + mem_addr_hd)

            self.execution_log.append({
                "simulated_event": True,
                "address": pending["address"],
                "code_bytes": pending.get("code_bytes", b""),
                "mnemonic": pending["mnemonic"],
                "op_str": pending["op_str"],
                "cycles": cycles,
                "start_cycle": start_cycle,           # cycle at which the instruction begins
                "cumulative_cycle": self.total_cycles,  # cycle at which it completes
                "branch_taken": branch_taken,
                "registers": {f"r{r}": post_regs[r] for r in range(8)},
                "reg_transitions": reg_transitions,
                "mem_events": mem_evts,
                "simulated_mem_data_hw": mem_data_hw,
                "simulated_mem_data_hd": mem_data_hd,
                "simulated_mem_addr_hd": mem_addr_hd,
                "simulated_reg_hd": reg_hd_sum,
                "simulated_opcode_hw": op_hw,
                "simulated_total_hw": simulated_hw_leakage,
                "simulated_total_hd": simulated_hd_leakage
            })
            self.reg_history = {r: post_regs[r] for r in range(13)}
            pending.clear()

        def hook_code(uc_inst, address, size, user_data):
            code_bytes = bytes(uc_inst.mem_read(address, size))
            current_regs = [uc_inst.reg_read(rid) for rid in _GPR_IDS]

            # Registers right now = result of the PREVIOUS instruction: finish it first.
            finalize_pending(current_regs, address)

            decoded = self._decode(address, code_bytes)
            if decoded is None:
                return
            mnemonic, op_str, n_regs = decoded
            pending.update({
                "address": address,
                "size": size,
                "code_bytes": code_bytes,
                "mnemonic": mnemonic,
                "op_str": op_str,
                "n_regs": n_regs,
                "pre_regs": current_regs,
            })

        h_code = uc.hook_add(unicorn.UC_HOOK_CODE, hook_code)
        h_mem = uc.hook_add(unicorn.UC_HOOK_MEM_READ | unicorn.UC_HOOK_MEM_WRITE, hook_mem)
        try:
            uc.emu_start(start_addr | 1, stop_addr, count=max_instructions)
        finally:
            uc.hook_del(h_code)
            uc.hook_del(h_mem)

        # Finish the last instruction (no later hook will do it)
        final_regs = [uc.reg_read(rid) for rid in _GPR_IDS]
        finalize_pending(final_regs, uc.reg_read(UC_ARM_REG_PC) & ~1)

        return self.execution_log
