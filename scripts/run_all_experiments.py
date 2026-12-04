import sys
import os
import time

sys.path.insert(0, os.path.abspath("."))

from scripts.run_phase1_investigation import main as phase1_main
from scripts.run_phase2_cpa import run_phase2
from scripts.run_phase3_waveform import run_phase3
from scripts.run_phase4_execution import run_phase4
from scripts.run_phase5_framework import run_phase5
from scripts.run_phase6_evaluation import run_phase6

def run_all():
    print("=" * 75)
    print("INSTRUCTION-AWARE POWER LEAKAGE ANALYSIS FRAMEWORK FOR ARM CORTEX-M0")
    print("MASTER EXPERIMENTAL RUNNER")
    print("=" * 75)
    
    t_start = time.time()
    
    print("\n>>> STARTING PHASE 1: DATASET INVESTIGATION...")
    phase1_main()
    
    print("\n>>> STARTING PHASE 2: STATISTICAL LEAKAGE ANALYSIS (CPA)...")
    run_phase2()
    
    print("\n>>> STARTING PHASE 3: WAVEFORM & LEAKAGE LOCALIZATION...")
    run_phase3()
    
    print("\n>>> STARTING PHASE 4: INSTRUCTION EXECUTION & LEAKAGE SIMULATION...")
    run_phase4()
    
    print("\n>>> STARTING PHASE 5: MODULAR FRAMEWORK INTEGRATION...")
    run_phase5()
    
    print("\n>>> STARTING PHASE 6: MODEL EVALUATION & NOISE BENCHMARKS...")
    run_phase6()
    
    total_time = time.time() - t_start
    print("\n" + "=" * 75)
    print(f"ALL EXPERIMENTAL PHASES COMPLETED SUCCESSFULLY IN {total_time:.2f} SECONDS.")
    print("Artifacts, plots, CSV datasets, and reports are available in results/ and reports/.")
    print("=" * 75)

if __name__ == "__main__":
    run_all()

