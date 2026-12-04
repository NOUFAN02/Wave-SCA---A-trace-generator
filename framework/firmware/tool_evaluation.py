from typing import Dict, Any, List

def evaluate_execution_tools() -> List[Dict[str, Any]]:
    """
    Systematic comparison of ARM Cortex-M0 execution and side-channel analysis tools.
    Evaluates:
      - ELMO (Bristol)
      - Rainbow (Ledger Donjon)
      - QEMU
      - Unicorn / Capstone Engine
    """
    tools = [
        {
            "tool_name": "ELMO (Bristol)",
            "execution_traces": "Yes (Instruction-accurate Cortex-M0 Thumb model)",
            "register_values": "Yes (Internal register tracking)",
            "memory_access": "Yes (Tracks bus transitions)",
            "cycle_information": "Yes (Hardware cycle timing)",
            "hw_hd_leakage": "Yes (Regression models fitted to physical STM32F0308 Cortex-M0)",
            "configurable_leakage": "Moderate (Pre-trained polynomial/interaction weights)",
            "availability_status": "External C tool / Academic build (Not natively packaged in Python)",
            "suitability_notes": "Ground-truth reference for instruction-level leakage modeling; requires external compilation."
        },
        {
            "tool_name": "Rainbow (Ledger Donjon)",
            "execution_traces": "Yes (Disassembly hook via Capstone)",
            "register_values": "Yes (Register read/write hooks)",
            "memory_access": "Yes (Address and Value tracing hooks)",
            "cycle_information": "Partial (Instruction count, not exact hardware cycle latency)",
            "hw_hd_leakage": "Yes (Native HammingWeight & HammingDistance models)",
            "configurable_leakage": "High (Python-extensible leakage classes)",
            "availability_status": "Installed in workspace Python environment (v2.8.0 / v2.0)",
            "suitability_notes": "Well suited for rapid Python-native side-channel emulation."
        },
        {
            "tool_name": "QEMU (qemu-arm)",
            "execution_traces": "Yes (via TCG plugin or GDB interface)",
            "register_values": "Yes (via GDB / QEMU plugins)",
            "memory_access": "Yes (via memory plugins)",
            "cycle_information": "No (TCG translates basic blocks; cycles not hardware accurate)",
            "hw_hd_leakage": "No (Requires custom external plugins / scripts)",
            "configurable_leakage": "Low (Requires C TCG instrumentation)",
            "availability_status": "External system binary (Not present on current host)",
            "suitability_notes": "High speed functional emulator, but lacks cycle accuracy and native SCA leakage models."
        },
        {
            "tool_name": "Unicorn + Capstone + Keystone",
            "execution_traces": "Yes (Fine-grained per-instruction UC_HOOK_CODE)",
            "register_values": "Yes (Direct register inspection UC_HOOK_MEM/CODE)",
            "memory_access": "Yes (Full bus address & data inspection UC_HOOK_MEM_READ/WRITE)",
            "cycle_information": "Yes (Programmatic Cortex-M0 instruction cycle mapping: ALU=1, LDR=2, STR=2, B=1-3)",
            "hw_hd_leakage": "Yes (Full custom HW/HD on registers, address bus, data bus)",
            "configurable_leakage": "Extremely High (Fully programmable in Python)",
            "availability_status": "Fully installed and verified in workspace Python environment",
            "suitability_notes": "Optimal execution engine for our reproducible framework: deterministic, zero external dependency."
        }
    ]
    return tools

