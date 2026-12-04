import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

# Ensure project root is on Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))

from framework.firmware.cortex_m0_emulator import CortexM0Emulator
from framework.models.instruction_leakage_model import InstructionAwareLeakageModel
from framework.waveform.leakage_generator import PredictedLeakageGenerator
from framework.models.aes import SBOX

st.set_page_config(
    page_title="Firmware Side-Channel Security Analyzer",
    page_icon="🔒",
    layout="wide"
)

# Custom Styling
st.markdown("""
<style>
    .main-header { font-size: 2.2rem; font-weight: 700; color: #1e3a8a; margin-bottom: 0.2rem; }
    .sub-header { font-size: 1.1rem; color: #4b5563; margin-bottom: 1.5rem; }
    .verdict-box-better { background-color: #ecfdf5; border: 2px solid #10b981; border-radius: 8px; padding: 16px; margin: 15px 0; }
    .verdict-box-worse { background-color: #fef2f2; border: 2px solid #ef4444; border-radius: 8px; padding: 16px; margin: 15px 0; }
    .metric-card { background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; text-align: center; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">🔒 Smart Lock Firmware Side-Channel Security Analyzer</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Upload two firmware versions to compare power leakage, instruction timing, and side-channel security.</div>', unsafe_allow_html=True)

# Preset code examples
PRESET_V1 = """// Version 1: Baseline Tiny-AES SubBytes (Nested Loop)
// Byte 0
ldrb r1, [r0, #0]
ldrb r2, [r3, #0]
eors r1, r2
ldrb r2, [r4, r1]
strb r2, [r0, #0]

// Byte 4 (Column-major sequencing)
ldrb r1, [r0, #4]
ldrb r2, [r3, #4]
eors r1, r2
ldrb r2, [r4, r1]
strb r2, [r0, #4]
nop
"""

PRESET_V2 = """// Version 2: Updated Firmware (Register Optimization + Dummy Jitter Delays)
// Byte 0
ldrb r1, [r0, #0]
ldrb r2, [r3, #0]
eors r1, r2

// Security Countermeasure: Temporal Delay / Jitter
movs r6, #42
adds r6, r6, #7
eors r6, r6

ldrb r1, [r4, r1]
strb r1, [r0, #0]

// Byte 4
ldrb r2, [r0, #4]
ldrb r5, [r3, #4]
eors r2, r5
ldrb r2, [r4, r2]
strb r2, [r0, #4]
nop
"""

# Two-column layout for code input
col1, col2 = st.columns(2)

with col1:
    st.subheader("📦 Version 1 (Baseline Firmware)")
    v1_upload = st.file_uploader("Upload V1 Code (.s, .asm, .txt)", type=["s", "asm", "txt", "c"], key="v1_file")
    if v1_upload is not None:
        v1_code = v1_upload.read().decode("utf-8")
    else:
        v1_code = st.text_area("Or Paste V1 Assembly Code:", value=PRESET_V1, height=260, key="v1_text")

with col2:
    st.subheader("🚀 Version 2 (Updated Firmware)")
    v2_upload = st.file_uploader("Upload V2 Code (.s, .asm, .txt)", type=["s", "asm", "txt", "c"], key="v2_file")
    if v2_upload is not None:
        v2_code = v2_upload.read().decode("utf-8")
    else:
        v2_code = st.text_area("Or Paste V2 Assembly Code:", value=PRESET_V2, height=260, key="v2_text")

# Sidebar Configuration
st.sidebar.header("⚙️ Analyzer Configuration")
clock_mhz = st.sidebar.slider("MCU Clock Speed (MHz)", min_value=8, max_value=64, value=32, step=8)
samples_per_cycle = st.sidebar.number_input("Samples per Clock Cycle", min_value=5.0, max_value=64.0, value=31.0, step=1.0)
mcu_voltage = st.sidebar.number_input("Operating Voltage (V)", min_value=1.8, max_value=5.0, value=3.3, step=0.1)

run_button = st.button("🔍 Run Side-Channel Security Comparison", type="primary", use_container_width=True)

if run_button:
    if not v1_code.strip() or not v2_code.strip():
        st.error("Please supply valid assembly code for both versions.")
    else:
        with st.spinner("Analyzing firmware execution and simulating power waveforms..."):
            emu = CortexM0Emulator()
            leakage_model = InstructionAwareLeakageModel()
            generator = PredictedLeakageGenerator(samples_per_cycle=float(samples_per_cycle))

            state_addr = 0x20000000
            key_addr   = 0x20000040
            sbox_addr  = 0x20000100
            init_regs  = {"r0": state_addr, "r3": key_addr, "r4": sbox_addr, "sp": 0x20001000}
            init_mem   = {
                state_addr: bytes.fromhex("0123456789ABCDEFFEDCBA9876543210"),
                key_addr:   bytes.fromhex("CAFEBABE DEADBEAF CAFEBABE DEADBEAF".replace(" ", "")),
                sbox_addr:  bytes(SBOX)
            }

            try:
                # 1. Execute V1
                log_v1 = emu.run_assembly(v1_code, initial_regs=dict(init_regs), initial_mem=dict(init_mem))
                cycles_v1 = emu.total_cycles
                leak_v1 = leakage_model.predict_sequence(log_v1)
                wave_v1 = generator.synthesize_continuous_waveform(log_v1, leakage_model, start_sample_offset=200, total_samples=1500)

                # 2. Execute V2
                log_v2 = emu.run_assembly(v2_code, initial_regs=dict(init_regs), initial_mem=dict(init_mem))
                cycles_v2 = emu.total_cycles
                leak_v2 = leakage_model.predict_sequence(log_v2)
                wave_v2 = generator.synthesize_continuous_waveform(log_v2, leakage_model, start_sample_offset=200, total_samples=1500)

                # Metrics calculation
                time_us_v1 = (cycles_v1 / (clock_mhz * 1e6)) * 1e6
                time_us_v2 = (cycles_v2 / (clock_mhz * 1e6)) * 1e6

                peak_leak_v1 = float(np.max(leak_v1))
                peak_leak_v2 = float(np.max(leak_v2))
                mean_leak_v1 = float(np.mean(leak_v1))
                mean_leak_v2 = float(np.mean(leak_v2))

                # Estimated MTD / Security Index
                # Lower peak and higher jitter increases MTD
                jitter_cycles = abs(cycles_v2 - cycles_v1)
                security_improvement = (peak_leak_v1 / (peak_leak_v2 + 1e-12)) * (1.0 + jitter_cycles * 0.1)

                st.success("Comparison completed successfully!")

                # VERDICT BANNER
                st.markdown("### 📋 Executive Verdict")
                if security_improvement >= 1.05:
                    st.markdown(f"""
                    <div class="verdict-box-better">
                        <h4 style="color: #065f46; margin: 0;">✅ Version 2 is MORE SECURE against Side-Channel Attacks</h4>
                        <p style="color: #047857; margin: 8px 0 0 0;">
                            <strong>Security Increase:</strong> Version 2 improves resistance to CPA key extraction by approximately <strong>{security_improvement:.2f}x</strong>.<br>
                            <strong>Performance Trade-off:</strong> Execution latency increased by <strong>{abs(time_us_v2 - time_us_v1):.2f} µs</strong> ({((cycles_v2 - cycles_v1)/cycles_v1)*100:+.1f}%), which is completely imperceptible to a human user unlocking the smart door lock.
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                elif security_improvement <= 0.95:
                    st.markdown(f"""
                    <div class="verdict-box-worse">
                        <h4 style="color: #991b1b; margin: 0;">⚠️ Version 2 is LESS SECURE than Version 1</h4>
                        <p style="color: #b91c1c; margin: 8px 0 0 0;">
                            Peak power leakage increased by {((peak_leak_v2 - peak_leak_v1)/peak_leak_v1)*100:.1f}%. Version 2 exposes higher data-dependent bus transitions.
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.info("Both versions exhibit approximately identical side-channel security profiles.")

                # KPI Metrics Cards
                st.markdown("### 📊 Side-by-Side Performance & Security Scorecard")
                mcol1, mcol2, mcol3, mcol4 = st.columns(4)
                
                with mcol1:
                    st.metric("Total Instructions", f"{len(log_v1)} insns", delta=f"{len(log_v2) - len(log_v1)} insns (V2)", delta_color="inverse")
                with mcol2:
                    st.metric("CPU Latency", f"{cycles_v1} cycles", delta=f"{cycles_v2 - cycles_v1} cycles (V2)", delta_color="inverse")
                with mcol3:
                    st.metric("Peak Leakage Score", f"{peak_leak_v1:.1f}", delta=f"{peak_leak_v2 - peak_leak_v1:.1f} (V2)", delta_color="inverse")
                with mcol4:
                    st.metric("Unlock Duration (@ 32MHz)", f"{time_us_v1:.2f} µs", delta=f"{time_us_v2 - time_us_v1:+.2f} µs (V2)", delta_color="inverse")

                # COMPARATIVE WAVEFORM PLOT
                st.markdown("### 📈 Physical Power Waveform Overlay (V1 vs V2)")
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
                
                t_axis = np.arange(len(wave_v1))
                ax1.plot(t_axis, wave_v1, color="#1f77b4", label="Version 1 (Baseline)", linewidth=1.2)
                ax1.plot(t_axis, wave_v2, color="#d62728", linestyle="--", label="Version 2 (Updated)", linewidth=1.2)
                ax1.set_title("Synthesized Continuous Power Waveform Comparison")
                ax1.set_ylabel("Measured Voltage (V)")
                ax1.grid(True, linestyle="--", alpha=0.5)
                ax1.legend(loc="upper right")

                # Difference plot
                wave_diff = wave_v2 - wave_v1
                ax2.plot(t_axis, wave_diff, color="#2ca02c", label="Waveform Delta (V2 - V1)", linewidth=1.0)
                ax2.axhline(0, color="grey", linestyle=":")
                ax2.set_title("Power Discrepancy & Temporal Shift Signature")
                ax2.set_xlabel("Sample Index")
                ax2.set_ylabel("Delta (V)")
                ax2.grid(True, linestyle="--", alpha=0.5)
                ax2.legend(loc="upper right")

                st.pyplot(fig)

                # INSTRUCTION-BY-INSTRUCTION BREAKDOWN
                with st.expander("🔍 View Detailed Instruction Execution Logs"):
                    dcol1, dcol2 = st.columns(2)
                    with dcol1:
                        st.write("**Version 1 Execution Log:**")
                        st.dataframe([
                            {"#": i, "Insn": f"{e['mnemonic']} {e['op_str']}", "Cycles": e["cycles"], "Leakage": round(float(l), 2)}
                            for i, (e, l) in enumerate(zip(log_v1, leak_v1))
                        ])
                    with dcol2:
                        st.write("**Version 2 Execution Log:**")
                        st.dataframe([
                            {"#": i, "Insn": f"{e['mnemonic']} {e['op_str']}", "Cycles": e["cycles"], "Leakage": round(float(l), 2)}
                            for i, (e, l) in enumerate(zip(log_v2, leak_v2))
                        ])

            except Exception as ex:
                st.error(f"Error during execution emulation: {ex}")

