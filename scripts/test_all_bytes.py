import sys
import os
sys.path.insert(0, os.path.abspath("."))
import numpy as np
from framework.cpa.cpa_engine import CPAEngine
from framework.models.leakage_models import SBoxOutputHW

with open("data/plaintext_new.txt", "r") as f:
    plaintexts = np.array([
        list(bytes.fromhex(line.strip()))
        for line in f if line.strip()
    ], dtype=np.uint8)

cpa = CPAEngine()
hw = SBoxOutputHW()

print(f"{'Byte':>4} | {'Candidate':>9} | {'Correlation':>11} | {'Peak Sample':>11} | {'Runner-up':>9} | {'Margin':>8}")
print("-" * 65)

candidates = []
for b in range(16):
    res = cpa.run_cpa(
        plaintexts=plaintexts,
        byte_idx=b,
        leakage_model=hw,
        trace_indices=np.arange(2000),
        sample_range=(2000, 6500),
        sample_step=2
    )
    candidates.append(res['best_guess'])
    print(f"{b:4d} | 0x{res['best_guess']:02X}      | {res['best_corr']:+11.4f} | {res['best_sample']:11d} | 0x{res['runner_up']:02X}      | {res['margin']:8.4f}")

key_hex = bytes(candidates).hex().upper()
print("-" * 65)
print(f"Recovered 16-byte Candidate Key: {key_hex}")
