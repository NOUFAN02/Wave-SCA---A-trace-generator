import numpy as np
from typing import Dict, Any, List, Optional
from framework.models.aes import HW_LUT

class InstructionAwareLeakageModel:
    """
    Parametric Instruction-Aware Statistical Power Leakage Model (Full-Rank Formulation).
    
    Eliminates dummy-variable multicollinearity by setting ALU as the reference baseline opcode:
      - w_baseline: Quiescent single-cycle core power (reference ALU instruction)
      - w_load: Additional power when executing an LDR / LDRB memory read
      - w_store: Additional power when executing an STR / STRB memory write
      - w_reg_hd: Register transition switching distance (Hamming Distance)
      - w_mem_data_hw: Memory data bus Hamming Weight
      - w_mem_data_hd: Memory data bus transition Hamming Distance
      - w_mem_addr_hd: Memory address bus transition Hamming Distance
      - w_interaction: Non-linear interaction term (mem_data_hw * reg_hd)
    """
    def __init__(
        self,
        w_baseline: float = 1.0,
        w_load: float = 0.5,
        w_store: float = 0.5,
        w_reg_hd: float = 0.1,
        w_mem_data_hw: float = 0.2,
        w_mem_data_hd: float = 0.1,
        w_mem_addr_hd: float = 0.0,
        w_interaction: float = 0.01,
        w_alu: float = 0.0  # Kept for backward compatibility
    ):
        self.weights = {
            "baseline": float(w_baseline + w_alu),
            "load": float(w_load),
            "store": float(w_store),
            "reg_hd": float(w_reg_hd),
            "mem_data_hw": float(w_mem_data_hw),
            "mem_data_hd": float(w_mem_data_hd),
            "mem_addr_hd": float(w_mem_addr_hd),
            "interaction": float(w_interaction)
        }

    def predict_instruction_event_leakage(self, event: Dict[str, Any]) -> float:
        """Predict the scalar leakage of a single instruction event."""
        w = self.weights
        leak = w["baseline"]
        
        mnemonic = event.get("mnemonic", "").lower()
        if "ldr" in mnemonic:
            leak += w["load"]
        elif "str" in mnemonic:
            leak += w["store"]
            
        reg_hd = float(event.get("simulated_reg_hd", 0))
        data_hw = float(event.get("simulated_mem_data_hw", 0))
        data_hd = float(event.get("simulated_mem_data_hd", 0))
        addr_hd = float(event.get("simulated_mem_addr_hd", 0))
        
        leak += w["reg_hd"] * reg_hd
        leak += w["mem_data_hw"] * data_hw
        leak += w["mem_data_hd"] * data_hd
        leak += w["mem_addr_hd"] * addr_hd
        leak += w["interaction"] * (data_hw * reg_hd)
        
        return float(leak)

    def predict_sequence(self, execution_log: List[Dict[str, Any]]) -> np.ndarray:
        """Generate predicted discrete instruction-level leakage sequence for an execution log."""
        return np.array([
            self.predict_instruction_event_leakage(evt)
            for evt in execution_log
        ], dtype=np.float32)
