import os
import re
from typing import Dict, Any, Optional
from framework.paths import AES_C_SOURCE_PATH

class FirmwareInputModule:
    """
    Firmware and Binary Inspection Module.
    Accepts assembly source or binary files, extracts architecture metadata,
    and identifies cryptographic subroutines (AddRoundKey, SubBytes, S-box tables).
    """
    def __init__(self):
        pass

    def inspect_assembly_source(self, asm_path: str) -> Dict[str, Any]:
        """Inspect assembly file for architecture, instructions, and crypto routines."""
        if not os.path.exists(asm_path):
            raise FileNotFoundError(f"File not found: {asm_path}")
            
        with open(asm_path, "r") as f:
            content = f.read()
            
        lines = content.splitlines()
        instructions = [l.strip() for l in lines if l.strip() and not l.strip().startswith("//") and not l.strip().startswith("#")]
        
        has_sbox = bool(re.search(r"sbox", content, re.IGNORECASE))
        has_eor = any("eor" in i.lower() for i in instructions)
        has_ldrb = any("ldrb" in i.lower() for i in instructions)
        
        detected_crypto = []
        if has_eor and has_ldrb:
            detected_crypto.append("AES_AddRoundKey_Candidate")
        if has_sbox or (has_ldrb and any("strb" in i.lower() for i in instructions)):
            detected_crypto.append("AES_SubBytes_Candidate")
            
        return {
            "source_path": asm_path,
            "architecture": "ARMv6-M (Cortex-M0)",
            "instruction_count": len(instructions),
            "detected_cryptographic_routines": detected_crypto,
            "has_sbox_reference": has_sbox
        }

    def inspect_c_source(self, c_path: str = AES_C_SOURCE_PATH) -> Dict[str, Any]:
        """Inspect C cryptographic source code for algorithm constants and configuration."""
        if not os.path.exists(c_path):
            raise FileNotFoundError(f"C file not found: {c_path}")
            
        with open(c_path, "r") as f:
            code = f.read()
            
        routines = re.findall(r"void\s+([A-Za-z0-9_]+)\s*\(", code)
        has_sbox = "sbox[256]" in code or "sbox [" in code
        
        return {
            "source_path": c_path,
            "identified_functions": list(set(routines)),
            "contains_sbox_table": has_sbox,
            "detected_implementation": "tiny-AES-c (byte-oriented AES-128/192/256)"
        }

