"""
check_features.py  -  quick sanity check for the emulator features.

Run from the folder that CONTAINS your `framework/` package (e.g. your project folder):
    python check_features.py

It tells you:
  1. which cortex_m0_emulator.py file Python is really importing
  2. whether mem_addr_hd is non-zero (it should be, for ~95 of 113 events)
  3. whether memory/register effects are attached to the CORRECT instruction
     (each ldrb/strb must own exactly one memory event; ALU ops must own none)
"""
import sys, os, numpy as np

# Find the folder that contains `framework/` by walking up from this file and the current folder.
def _find_root():
    for start in (os.path.abspath(os.path.dirname(__file__)), os.getcwd()):
        d = start
        while True:
            if os.path.isdir(os.path.join(d, "framework")):
                return d
            parent = os.path.dirname(d)
            if parent == d:
                break
            d = parent
    sys.exit("Could not find a 'framework' folder above this script or the current folder.")

ROOT = _find_root()
print("Project root (contains framework/):", ROOT)
sys.path.insert(0, ROOT)
import framework.firmware.cortex_m0_emulator as emu_mod
from framework.firmware.aes_execution_pipeline import AESExecutionPipeline
from framework.models.aes import SBOX

print("Emulator file in use:", emu_mod.__file__)

key = np.array(list(bytes.fromhex("CAFEBABEDEADBEAFCAFEBABEDEADBEAF")), dtype=np.uint8)
pt = np.random.default_rng(1).integers(0, 256, 16, dtype=np.uint8)
log = AESExecutionPipeline().run_trace_simulation(pt, key)["execution_log"]

nz = sum(e.get("simulated_mem_addr_hd", 0) > 0 for e in log)
print(f"Events: {len(log)} | events with non-zero mem_addr_hd: {nz}  (expect ~95)")

bad = [i for i, e in enumerate(log)
       if (e["mnemonic"] in ("ldrb", "strb")) != (len(e["mem_events"]) == 1)]
print("Instructions with the wrong number of memory events:", bad if bad else "none  -> OK")

hw = lambda x: bin(int(x)).count("1")
e = log[65]
print("S-box lookup (event 65):", e["mnemonic"], e["op_str"],
      "| mem HW in log =", e["simulated_mem_data_hw"],
      "| expected HW(SBOX(P0^K0)) =", hw(SBOX[pt[0] ^ key[0]]))