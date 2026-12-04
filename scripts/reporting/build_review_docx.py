"""
Build reports/technical_report_for_review.docx from the technical report content, with
equations rendered as images (matplotlib mathtext) and native Word tables.

Run from the project root:  python scripts/reporting/build_review_docx.py
"""
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

EQ_DIR = os.path.join("reports", "figures", "eq")
os.makedirs(EQ_DIR, exist_ok=True)


def render_eq(name, tex, fontsize=16):
    path = os.path.join(EQ_DIR, f"{name}.png")
    fig = plt.figure(figsize=(0.1, 0.1))
    fig.text(0, 0, f"${tex}$", fontsize=fontsize)
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.06, transparent=False, facecolor="white")
    plt.close(fig)
    return path


EQS = {
    "eq1a": r"v(t) = s(t) + d(t) + n(t)",
    "eq1":  r"p_e = \mathrm{off} + \mathrm{spc}\cdot c_e, \qquad \mathrm{spc} = \frac{T_{\mathrm{round}}}{C_{\mathrm{round}}} = \frac{16608}{1063} = 15.6237",
    "eq2":  r"s(t) = c + (T_{\mathrm{clk}} * h_{\mathrm{clk}})(t) + \sum_{g} (T_g * h_g)(t) + \sum_{q} (T_q * h_q)(t)",
    "eq3":  r"T_g(t)=\sum_{e:\,\mathrm{grp}(e)=g}\delta(t-p_e), \quad T_{\mathrm{clk}}(t)=\sum_{j}\delta(t-(\mathrm{off}+\mathrm{spc}\cdot j))",
    "eq4":  r"d(t) = \sum_{e}\sum_{f} (x_{e,f}-\bar{x}_{f})\, k_{\mathrm{grp}(e),f}(t-p_e)",
    "eq5":  r"n(t) = \sigma\,(w * \kappa)(t), \qquad w(t)\sim\mathcal{N}(0,1)\ \mathrm{i.i.d.}",
    "eq6":  r"h = B\,w",
    "eq7":  r"\hat{w} = \arg\min_{w}\; \|X w - y\|_2^2 + \lambda\,\|w\|_2^2, \qquad \hat{w} = (X^{\top} X + \lambda I)^{-1} X^{\top} y",
    "pdyn": r"P_{\mathrm{dyn}}=\alpha C V_{DD}^2 f",
}
EQ_PATHS = {k: render_eq(k, v) for k, v in EQS.items()}

doc = Document()
st = doc.styles["Normal"]
st.font.name = "Calibri"; st.font.size = Pt(10.5)
for lvl, sz in [("Title", 20), ("Heading 1", 14), ("Heading 2", 12)]:
    s = doc.styles[lvl]; s.font.name = "Calibri Light" if lvl == "Title" else "Calibri"
    s.font.size = Pt(sz)


def para(text="", bold=False, italic=False, size=None, align=None, color=None):
    p = doc.add_paragraph()
    if align:
        p.alignment = align
    if text:
        r = p.add_run(text); r.bold = bold; r.italic = italic
        if size:
            r.font.size = Pt(size)
        if color:
            r.font.color.rgb = RGBColor(*color)
    return p


def eq(name, width=None):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    img = EQ_PATHS[name]
    from PIL import Image
    w, h = Image.open(img).size
    disp_w = width or min(6.2, w / 200.0)
    p.add_run().add_picture(img, width=Inches(disp_w))
    return p


def table(headers, rows, widths=None, bold_last_cols=None):
    t = doc.add_table(rows=1, cols=len(headers)); t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(headers):
        c = t.rows[0].cells[j]; c.text = ""
        r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(9)
    for row in rows:
        cells = t.add_row().cells
        for j, val in enumerate(row):
            cells[j].text = ""
            r = cells[j].paragraphs[0].add_run(str(val)); r.font.size = Pt(9)
            if bold_last_cols and j in bold_last_cols:
                r.bold = True
    if widths:
        for row in t.rows:
            for j, wdt in enumerate(widths):
                row.cells[j].width = Inches(wdt)
    return t


# ----------------------------------------------------------------- content
doc.add_paragraph("A Waveform-Level Instruction Leakage Simulator for ARM Cortex-M0, "
                  "Calibrated from Measured Power Traces", style="Title")
para("Author: [Student name] (MSc candidate)", bold=True)
para("For review by: [Assistant Professor name]")
para("Date: 2026-11-28")
para("Target: ARM Cortex-M0 (ARMv6-M, Thumb); tiny-AES-c; AES-128; fixed key "
     "CA FE BA BE DE AD BE AF CA FE BA BE DE AD BE AF")

doc.add_heading("Abstract", level=1)
para("We present a simulator that maps a firmware binary and its input to a continuous, "
     "sample-level power trace for a specific ARM Cortex-M0 measurement setup, including the "
     "data-dependent (key) leakage an attacker exploits. A deterministic instruction-set emulator "
     "supplies the instruction stream and its data; a learned, physically motivated regression "
     "model turns each instruction into a time-domain voltage pulse. All model parameters are "
     "fitted from measured traces by ridge regression. Trained only on the first AES round, the "
     "model predicts the measured waveform of the nine unseen rounds with R\u00b2 = 0.61, versus "
     "0.42 for a re-implemented ABBY/ELMO-style cycle-level model and 0.15 for ELMO's published "
     "coefficients on the same data. It reproduces the measured first-order leakage of all four "
     "round-1 operations for all 16 key bytes, and enables a profiled attack from a small "
     "measurement budget. This report gives the continuous-tracing formulation (\u00a73) with a "
     "complete notation table (\u00a73.5), states the data split and evaluation in technical terms "
     "(\u00a74), consolidates all quantitative results into tables (\u00a75), and details the "
     "machine-learning model with an architecture diagram (\u00a76, Fig. 1).")

doc.add_heading("1. Problem statement", level=1)
para("A side-channel leakage simulator predicts a device's power trace from code, so that "
     "data-dependent leakage can be assessed without repeated physical measurement. Existing "
     "instruction-level simulators for the Cortex-M (ELMO, USENIX 2017; ABBY, ePrint 2021/1569) "
     "output one value per instruction or clock cycle. We instead synthesise the continuous "
     "waveform v(t) at the oscilloscope sample rate, because the physical trace is shaped by the "
     "analog power-delivery network and probe (ringing spanning tens of samples per cycle), which "
     "a one-value-per-cycle model cannot represent.")
para("Two deployment goals motivate the work: (i) leakage evaluation of candidate firmware "
     "without re-measurement; (ii) data-efficient profiling, i.e. generating synthetic profiling "
     "traces from a small real-trace budget.")

doc.add_heading("2. System overview (process flow)", level=1)
para("The pipeline (Fig. 1) has a deterministic front end and a learned back end.")
for n, txt in enumerate([
    "Emulation. The firmware binary is executed in an ARMv6-M emulator (Unicorn). For each "
    "executed instruction e it yields the mnemonic, start cycle c_e, and the data it handles "
    "(register transitions, memory bus values).",
    "Feature extraction. Each instruction is reduced to a feature vector (instruction group, "
    "pipeline context, and five numeric switching features; \u00a73).",
    "Timing. A single affine map places each instruction on the sample axis (Eq. 1).",
    "Learned synthesis. Each instruction stamps learned voltage pulses; data-dependent deviations "
    "add the leakage; coloured noise is added (Eqs. 2\u20136). Parameters are fitted by ridge "
    "regression on measured traces.",
    "Evaluation. Synthetic traces are scored against measured traces by R\u00b2, CPA/TVLA, and a "
    "profiled attack."], 1):
    doc.add_paragraph(txt, style="List Number")

p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.add_run().add_picture(os.path.join("reports", "figures", "architecture.png"), width=Inches(6.4))
para("Figure 1. Deterministic front end (emulator + timing, blue) and learned back end "
     "(ridge-fitted pulse kernels for shared waveform, data leakage and noise, green) feeding the "
     "continuous-waveform synthesis (orange). Measured traces (purple) are used only to fit the "
     "back end and to evaluate.", italic=True, size=9)

doc.add_heading("3. Continuous-tracing formulation", level=1)
para("The synthetic voltage at sample index t is the sum of a plaintext-independent shared "
     "waveform, a data-dependent leakage term, and noise:")
eq("eq1a")
doc.add_heading("3.1 Timing map", level=2)
para("The emulator counts architectural cycles; the measurement samples faster. One affine map "
     "converts an instruction's start cycle c_e to its sample position:")
eq("eq1")
para("spc (samples per cycle) is obtained from the measured round period T_round and the emulated "
     "cycles per round C_round; off fixes the first round-1 S-box access to its measured sample. A "
     "single global clock holds across all ten rounds (verified in \u00a75.1); no per-region "
     "time-warping is used.")
doc.add_heading("3.2 Shared waveform", level=2)
eq("eq2")
para("Here * denotes discrete convolution, and each T is an impulse train that places a unit spike "
     "at the sample position p_e of the relevant instructions (fractional positions are split "
     "linearly over the two adjacent samples):")
eq("eq3")
para("h_clk is the per-cycle pulse; h_g is the learned pulse shape of instruction group g (one per "
     "Thumb mnemonic, e.g. ldrb@load_flash); h_q is the additional pulse contributed by "
     "pipeline-context pair q = (previous class \u2192 current class).")
doc.add_heading("3.3 Data-dependent (key) leakage", level=2)
eq("eq4")
para("F is the set of five switching features of instruction e (register Hamming distance, Hamming "
     "weight of the written register value, memory-data Hamming weight, memory-data Hamming "
     "distance, memory-address Hamming distance); x_{e,f} is the feature value for the current "
     "input and x\u0304_f its mean over plaintexts, so only the data-dependent deviation enters "
     "d(t) (the mean is already in s(t)). k_{g,f} is a learned leakage pulse, one per (mnemonic "
     "group g, feature f). Features are Hamming weight/distance because dynamic CMOS power is "
     "proportional to the number of switching bits:")
eq("pdyn", width=1.8)
doc.add_heading("3.4 Noise", level=2)
eq("eq5")
para("\u03c3 is the measured residual standard deviation (\u2248 0.72 mV); \u03ba is a "
     "finite-impulse-response colouring filter whose magnitude response equals the measured "
     "residual noise spectrum, so synthetic noise matches the real noise in both level and "
     "spectral shape.")
doc.add_heading("3.5 Kernel parameterisation and notation", level=2)
para("Every pulse (h_clk, h_g, h_q, k_{g,f}) is expanded in a fixed smooth basis of overlapping "
     "triangle functions B (centres every 4 samples) with learned weights w:")
eq("eq6", width=1.3)
para("This limits the number of free parameters and enforces smoothness (physical pulses do not "
     "change abruptly). Weights w are obtained by ridge regression (\u00a76).")
para("Notation (all symbols used above).", bold=True)
table(["Symbol", "Meaning"], [
    ["t", "sample index (overview-trace coordinate)"],
    ["v(t)", "synthetic voltage at sample t"],
    ["s(t), d(t), n(t)", "shared-waveform, data-leakage, noise components of v(t)"],
    ["e", "an executed instruction"],
    ["c_e", "start cycle of e (emulator)"],
    ["p_e", "sample position of e (Eq. 1)"],
    ["off", "timing offset pinning the first S-box access"],
    ["spc", "samples per CPU cycle = 15.6237"],
    ["T_round, C_round", "measured samples / emulated cycles per AES round"],
    ["grp(e)", "instruction group of e (Thumb mnemonic \u00d7 memory class)"],
    ["G, Q, F", "sets of groups, pipeline-context pairs, switching features"],
    ["q", "pipeline pair (previous class \u2192 current class)"],
    ["T_g, T_q, T_clk", "impulse trains (Eq. 3)"],
    ["*", "discrete convolution"],
    ["\u03b4", "unit impulse (split linearly over fractional positions)"],
    ["h_clk, h_g, h_q", "learned pulse shapes (shared waveform)"],
    ["k_{g,f}", "learned leakage pulse for group g, feature f"],
    ["x_{e,f}, x\u0304_f", "switching-feature value and its plaintext mean"],
    ["B, w", "triangle basis matrix and learned weight vector (Eq. 6)"],
    ["c", "constant baseline level"],
    ["\u03c3, \u03ba, w", "noise level, colouring filter, white-noise draw (Eq. 5)"],
], widths=[1.8, 4.6])

doc.add_heading("4. Data and experimental protocol", level=1)
doc.add_heading("4.1 Datasets", level=2)
table(["Dataset", "Shape", "Coverage", "Role"], [
    ["trace_set_10k", "10,000 \u00d7 15,000", "round 0 + round 1 (\u22489%)", "fitting, per-trace eval, attack"],
    ["plaintext_new", "10,000 \u00d7 16", "random plaintexts, fixed key", "labels for all intermediates"],
    ["overview_trace", "1 \u00d7 181,831", "all 10 rounds; r=0.9955 vs dataset mean", "waveform validation (rounds 2\u201310)"],
], widths=[1.5, 1.4, 2.2, 1.7])
para("The 15,000-sample dataset window begins at overview sample 10,000. Per-trace "
     "(data-dependent) evaluation is therefore possible only in round 1; rounds 2\u201310 admit "
     "shape validation only (the single overview capture carries no exploitable per-trace "
     "variance).")
doc.add_heading("4.2 Split", level=2)
table(["Split", "Indices", "Use"], [
    ["Training pool", "0\u20135999", "1,500 traces drawn for kernel fitting"],
    ["Validation", "subset of training pool", "hyperparameter selection (\u03bb, kernel length, grouping)"],
    ["Test (held-out)", "6000\u20136999", "all reported per-trace and CPA results"],
    ["Reserve", "7000\u20139999", "unused"],
], widths=[1.4, 1.8, 3.6])
para("Rounds 2\u201310 of the overview trace are never used for fitting or model selection; they "
     "are an out-of-sample test. The leave-MixColumns-out test (\u00a75.4) additionally excludes "
     "all round-1 MixColumns samples from the leakage fit.")
doc.add_heading("4.3 Firmware identification", level=2)
para("The device binary was unknown. Candidate builds (gcc 7.2\u201314, -O0\u2026-Os) were compiled "
     "and scored by four clock-independent timing ratios (round period, intra-/inter-column S-box "
     "stride, lead-in, total length) against the measured trace. The unique match is tiny-AES-c, "
     "gcc 7.2.1 -Os (worst-ratio error 1.9%; next build >3%; the wrong build makes full-trace "
     "R\u00b2 collapse, \u00a75.4 row A).")
doc.add_heading("4.4 Evaluation metrics", level=2)
para("Coefficient of determination R\u00b2 = 1 \u2212 SS_res/SS_tot on held-out samples; Pearson r "
     "per trace; CPA peak |r| using the Hamming weight of an intermediate (mean over 16 bytes); and "
     "profiled-attack guessing entropy (mean rank of the true key byte) versus the number of attack "
     "traces.")

doc.add_heading("5. Results", level=1)
doc.add_heading("5.1 Waveform accuracy (shape and timing)", level=2)
para("Trained on round 1 only, evaluated on the measured overview trace.")
table(["Region", "Pearson r", "R\u00b2"], [
    ["Rounds 2\u20139 (unseen)", "0.80", "0.62"],
    ["Round 10 (unseen, no MixColumns)", "0.73", "0.53"],
    ["Whole encryption", "0.79", "0.61"],
], widths=[3.4, 1.5, 1.5], bold_last_cols={2})
para("The ten measured round periods are 16,608 \u00b1 1 samples, confirming the single global "
     "clock.")
doc.add_heading("5.2 Key-leakage fidelity (round 1, 1,000 held-out traces)", level=2)
para("CPA peak |r| with the Hamming weight of each intermediate, mean over 16 bytes.")
table(["Operation", "ELMO (pub.)", "ABBY-style", "Ours", "Measured"], [
    ["AddRoundKey0 (P\u2295K)", "0.140", "0.267", "0.299", "0.343"],
    ["SubBytes (SBox(P\u2295K))", "0.166", "0.380", "0.393", "0.408"],
    ["MixColumns", "0.139", "0.404", "0.413", "0.417"],
    ["AddRoundKey1 (MC\u2295K1)", "0.129", "0.176", "0.178", "0.177"],
    ["Leave-MixColumns-out: MixColumns", "0.151", "0.409", "0.382", "0.417"],
], widths=[2.4, 1.1, 1.1, 0.9, 1.1], bold_last_cols={3})
para("The noise floor of a CPA peak at 1,000 traces is |r| \u2248 0.12. CPA on 1,000 synthetic "
     "traces recovers the full key.")
doc.add_heading("5.3 Baseline comparison (identical firmware, timing, split, metrics)", level=2)
table(["Metric", "ELMO (pub.)", "ABBY-style", "Ours"], [
    ["Rounds 2\u201310 waveform R\u00b2", "0.151", "0.417", "0.611"],
    ["Rounds 2\u201310 waveform r", "0.392", "0.713", "0.791"],
    ["Round-1 held-out R\u00b2 (mean trace)", "0.134", "0.415", "0.518"],
], widths=[3.0, 1.2, 1.2, 1.0], bold_last_cols={3})
para("ELMO's coefficients, fitted on a different board, do not transfer (leakage near the noise "
     "floor; 957 of 6,220 executed instructions are unprofiled by ELMO), evidencing that leakage "
     "models must be calibrated per device.")
doc.add_heading("5.4 Ablation (same protocol for every row)", level=2)
para("Waveform:", bold=True)
table(["Configuration", "Round-1 held-out R\u00b2", "Rounds 2\u201310 R\u00b2"], [
    ["A. Wrong build (gcc 12 -O2)", "\u22120.252", "0.037"],
    ["B. Correct build, per-mnemonic pulses, short", "0.233", "0.213"],
    ["C. + long smooth pulses", "0.395", "0.384"],
    ["D. + pipeline context (final)", "0.518", "0.611"],
    ["E. + CPA-landmark stall corrections", "0.410", "0.322"],
    ["R. One value per instruction (ABBY/ELMO-style)", "0.415", "0.417"],
], widths=[3.6, 1.6, 1.4], bold_last_cols={1, 2})
para("Key leakage (MixColumns CPA peak |r|, measured 0.417):", bold=True)
table(["Configuration", "ARK0", "SubBytes", "MixColumns", "Leave-MC-out"], [
    ["Per-class kernels", "0.136", "0.335", "0.164", "0.150"],
    ["Per-mnemonic + written-value HW", "0.155", "0.374", "0.218", "0.273"],
    ["+ leakage kernels from \u221290 samples (final)", "0.299", "0.393", "0.413", "0.382"],
], widths=[2.8, 0.9, 1.0, 1.1, 1.1], bold_last_cols={3})
para("The timeline offset in the last row reflects that the measured leak occurs \u22484 cycles "
     "before the emulated instruction nominally carrying it (the round-1 S-box CPA peak corresponds "
     "to the store of the S-box output, not the table load).")
doc.add_heading("5.5 Data-efficient profiled attack", level=2)
para("Templates per key byte (pooled-covariance Gaussian over SNR-selected points of interest); "
     "attack on held-out real traces 6000\u20136999; guessing entropy averaged over 16 bytes.")
table(["Profiling source", "Bytes recovered (GE\u22641.5)", "Median attack traces"], [
    ["4,000 real profiling traces", "16/16", "75"],
    ["500 real profiling traces", "12/16", "75"],
    ["Synthetic from 500 real traces (ours)", "16/16", "75"],
], widths=[3.2, 2.0, 1.4], bold_last_cols={1})
para("Fitting the simulator on 500 real traces and generating synthetic profiling traces matches "
     "a 4,000-trace real profiling set and recovers 4 more bytes than the 500 real traces used "
     "directly.")

doc.add_heading("6. Machine-learning model", level=1)
doc.add_heading("6.1 Model class and rationale", level=2)
para("The learned back end is a regularised linear regression (ridge regression); there is no "
     "neural network. Linearity follows the additive CMOS switching-power model, yields "
     "interpretable per-instruction pulse shapes, and trains in minutes without a GPU. (ABBY "
     "reports a comparable linear model at R\u00b2_adj \u2248 0.58 and an MLP at r\u00b2 \u2248 0.77 "
     "on its per-cycle data; an MLP back end on the same features is identified as future work, "
     "\u00a77.)")
doc.add_heading("6.2 Design matrix", level=2)
para("For a window of samples, the regressors are the lagged impulse trains of \u00a73 convolved "
     "with the triangle basis B. Writing all stacked columns as X and the measured target as y:")
doc.add_paragraph("Shared waveform: columns are the clock train, each group train T_g, and each "
                  "pipeline-pair train T_q, each expanded over the basis; target is the measured "
                  "mean trace of round 1. Lag support [\u221210, 150] samples, basis step 4 "
                  "(\u2248862 parameters).", style="List Bullet")
doc.add_paragraph("Data leakage: columns are, per (group, feature), the train of switching-feature "
                  "deviations expanded over the basis; target is the per-trace residual (measured "
                  "trace \u2212 mean). Lag support [\u221290, 130] samples (\u22481,152 parameters); "
                  "the wider negative support captures the \u22484-cycle leak offset (\u00a75.4).",
                  style="List Bullet")
doc.add_heading("6.3 Estimator", level=2)
para("Weights minimise the penalised least-squares objective")
eq("eq7")
para("with \u03bb set from the training-set scale. Because instruction timing is data-independent, "
     "the leakage normal equations X\u1d40X and X\u1d40y are accumulated from per-trace sufficient "
     "statistics, so thousands of traces are fitted without forming full per-trace design matrices.")
doc.add_heading("6.4 Training procedure", level=2)
for txt in ["Emulate the training plaintexts; cache features x_{e,f}.",
            "Fit the shared kernels on the round-1 mean trace (Eq. 2).",
            "Fit the leakage kernels on per-trace residuals (Eq. 4) via Eq. 7.",
            "Fit the noise (\u03c3, \u03ba) from the post-fit residuals (Eq. 5).",
            "Select \u03bb, kernel length and grouping on the validation split; report on the "
            "held-out test split."]:
    doc.add_paragraph(txt, style="List Number")
para("Hyperparameters (selected on validation): shared \u03bb = 0.1, leakage \u03bb = 1e-2, basis "
     "step 4; mnemonic-level grouping; pipeline context = previous instruction class.")

doc.add_heading("7. Limitations and future work", level=1)
for txt in ["Single device, measurement setup, firmware (tiny-AES-c) and key.",
            "Key-leakage is measured only in round 1; rounds 2\u201310 share identical code and are "
            "predicted but cannot be validated per-trace (no full-length per-plaintext measurements).",
            "Rounds 2\u201310 validate the mean waveform only; \u224839% of their variance is "
            "unexplained, with the tallest peaks under-predicted.",
            "For key leakage the gain over the cycle-level baseline is modest; on code excluded "
            "from the fit the lower-parameter baseline generalises marginally better (0.409 vs 0.382).",
            "Generalisation to other firmware is untested; pulse shapes exist only for instructions "
            "present in AES."]:
    doc.add_paragraph(txt, style="List Number")
para("Future work: an MLP leakage back end (\u00a76.1); validation on a masked implementation and "
     "a second device; and a hybrid that shares pulse shapes across similar instructions to improve "
     "generalisation.")

doc.add_heading("8. Reproducibility", level=1)
para("All results are regenerated from the measured data by the scripts in scripts/ (firmware "
     "identification scripts/build_id/, waveform model scripts/timing/full_trace_model_v2.py, "
     "leakage model and round-1 test scripts/simulator/, baselines scripts/baseline/, ablation "
     "scripts/ablation/, profiled attack scripts/simulator/profiled_attack_v2.py). Current status "
     "and numbers are consolidated in docs/PROJECT_STATUS.md.")

out = os.path.join("reports", "technical_report_for_review.docx")
doc.save(out)
print("saved", out)
