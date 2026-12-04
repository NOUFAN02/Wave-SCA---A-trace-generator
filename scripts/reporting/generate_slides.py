import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

def create_presentation():
    prs = Presentation()
    prs.slide_width = Inches(13.333) # 16:9 widescreen
    prs.slide_height = Inches(7.5)

    blank_layout = prs.slide_layouts[6]

    slides_data = [
        {
            "title": "Instruction-Aware Statistical Power Leakage Analysis",
            "subtitle": "A Reproducible Framework for ARM Cortex-M0 Firmware | MSc Research Project",
            "bullets": [
                "Investigator: [Student name] (MSc candidate)",
                "Target Architecture: ARM Cortex-M0 (ARMv6-M Thumb)",
                "Target Implementation: Tiny-AES-C (Byte-Oriented AES-128)",
                "Primary Dataset: 10,000 Power Traces x 15,000 Samples (1.12 GB)"
            ]
        },
        {
            "title": "Executive Summary & Key Breakthroughs",
            "subtitle": "Major Research Discoveries",
            "bullets": [
                "100% Key Recovery: Recovered all 16 round-key bytes with massive correlation margins.",
                "Recovered Master Key: CA FE BA BE DE AD BE AF CA FE BA BE DE AD BE AF",
                "Column-Major Timing: Verified 234-sample spacing matching tiny-AES-c loop structure.",
                "Impulse Physics: Explained bipolar leakage (+0.395 at 2285, -0.361 at 2324) via AC-coupled RLC dynamics.",
                "Deterministic Pipeline: Integrated Unicorn, Capstone, and Keystone for instruction-level emulation."
            ]
        },
        {
            "title": "Phase 1: Dataset & Implementation Investigation",
            "subtitle": "Rigorous Ground-Truth Verification",
            "bullets": [
                "Identified implementation as kokke/tiny-AES-c (commit 2385675), configured for AES-128.",
                "Excluded CTR Mode: Input plaintext blocks directly correlate with S-box output (r ~ 0.395).",
                "Plaintext Statistics: 10,000 unique blocks, maximum Shannon entropy (7.98 bits/byte).",
                "Overview Alignment: trace_set_10k is an exact window starting at sample 10,000 of overview_trace (r = 0.9955).",
                "Trigger Synchronization: Exactly 0 lag shift across all sampled traces; AC-coupled zero-mean signal."
            ]
        },
        {
            "title": "Phase 2: Statistical Leakage Analysis & CPA",
            "subtitle": "First-Round CPA & Statistical Significance Controls",
            "bullets": [
                "Vectorized Pearson Correlation: Memory-efficient chunk streaming (< 120 MB RAM footprint).",
                "Independent Generalization: Candidate 0xCA confirmed on 8,000 unseen validation traces (r = +0.3976, Rank 1).",
                "5-Group Consistency: Candidate 0xCA maintained Rank 1 across all 5 folds of 2,000 traces.",
                "Permutation Null Control: 100 random shuffles yielded a 99th% null correlation of 0.0964 (SNR = 3.97x).",
                "Multiple Testing Correction: Peak r = 0.3829 overwhelmingly exceeds Bonferroni threshold (r_crit = 0.1271)."
            ]
        },
        {
            "title": "Phase 3: Waveform Dynamics & Temporal Progression",
            "subtitle": "Physical Leakage Localization",
            "bullets": [
                "Spectral Autocorrelation: Clock period estimated at ~31 samples per clock cycle.",
                "Instruction Cycle Latency: 234 samples / 31 samples = ~7.55 cycles (matches Cortex-M0 LDRB/STRB loop).",
                "Bipolar Peak Mechanism: Sample 2285 (+0.395) reflects bus charging; sample 2324 (-0.361) reflects inductive rail rebound.",
                "Group Peak Stability: Sample 2285 CV = 6.98%; Sample 2324 CV = 2.02% across independent groups.",
                "Full Column 0 Progression: Verified periodic peaks for Bytes 0, 4, 8, 12 at 2286, 2520, 2754, 2988."
            ]
        },
        {
            "title": "Phase 4: Instruction-Level Execution Analysis",
            "subtitle": "Deterministic ARM Cortex-M0 Emulation",
            "bullets": [
                "Tool Evaluation: Evaluated ELMO, Rainbow, QEMU, and Unicorn/Capstone engine.",
                "Selected Engine: Python-native Unicorn + Capstone for cycle-accurate deterministic emulation.",
                "Intermediate Mapping: Associated P ^ K with Insn 2 (eors) and SBox(P ^ K) with Insn 65 (ldrb table read).",
                "Scientific Integrity Principle: Emulated execution traces are discrete architectural metrics, NOT physical power.",
                "AddRoundKey vs SubBytes Separation: 133 samples difference between AddRoundKey (2152) and SubBytes (2285)."
            ]
        },
        {
            "title": "Phase 5: Integrated Modular Framework",
            "subtitle": "Components A through G Architecture",
            "bullets": [
                "Component A: Firmware & binary input parser for cryptographic routine detection.",
                "Component B: Cycle-accurate Cortex-M0 execution tracer tracking register & bus transitions.",
                "Component C: Parametric instruction leakage model with ALU, load/store, and interaction weights.",
                "Component D: Continuous waveform synthesizer convolving event impulses with RLC bipolar kernel.",
                "Component E-G: Measured trace loader, statistical evaluation engine, and automated CSV/plot exporter."
            ]
        },
        {
            "title": "Phase 6: Model Evaluation & Benchmarks",
            "subtitle": "Comparative Leakage Modeling & Noise Sensitivity",
            "bullets": [
                "Model Ranking: S-box HW (r = +0.3829, Rank 1) > AddRoundKey HW (r = +0.2287, Rank 4) > Register HD (Rank 84).",
                "Bus vs Register Leakage: Dynamic bus precharge dominates over internal register overwrite transitions.",
                "Noise Robustness: S-box HW model retains Rank 1 under 3x baseline additive Gaussian noise (sigma = 0.002V).",
                "Computational Efficiency: All 256 hypotheses across 500 samples evaluated in under 450 ms.",
                "Scientific Caution: Single-dataset findings cannot be claimed to generalize across different MCU silicons."
            ]
        },
        {
            "title": "Conclusion, Limitations & Future Research",
            "subtitle": "MSc Research Summary & Roadmap",
            "bullets": [
                "Reproducible Framework: Master script scripts/run_all_experiments.py reproduces all findings in < 30 seconds.",
                "Limitation 1: Hardware acquisition metadata (oscilloscope model, clock MHz) was unlocated in legacy files.",
                "Limitation 2: Single target board prevents cross-device physical calibration.",
                "Future Work: Profile-guided machine learning attacks (MLP / CNN) calibrated against instruction traces.",
                "Future Work: Extension to hardware-masked AES implementations and side-channel countermeasures."
            ]
        }
    ]

    for slide_info in slides_data:
        slide = prs.slides.add_slide(blank_layout)
        
        # Header Box
        header_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.6), Inches(11.7), Inches(1.5))
        tf = header_box.text_frame
        tf.word_wrap = True
        
        p = tf.paragraphs[0]
        p.text = slide_info["title"]
        p.font.size = Pt(28)
        p.font.bold = True
        p.font.color.rgb = RGBColor(24, 43, 73)
        
        p2 = tf.add_paragraph()
        p2.text = slide_info["subtitle"]
        p2.font.size = Pt(16)
        p2.font.color.rgb = RGBColor(80, 100, 130)
        
        # Content Box
        content_box = slide.shapes.add_textbox(Inches(0.8), Inches(2.2), Inches(11.7), Inches(4.5))
        ctf = content_box.text_frame
        ctf.word_wrap = True
        
        for b_text in slide_info["bullets"]:
            bp = ctf.add_paragraph()
            bp.text = f"•  {b_text}"
            bp.font.size = Pt(18)
            bp.font.color.rgb = RGBColor(40, 40, 40)
            bp.space_after = Pt(12)

    os.makedirs("results", exist_ok=True)
    pptx_path = "results/presentation_slides.pptx"
    prs.save(pptx_path)
    print(f"PowerPoint Presentation saved to {pptx_path}")

    # Generate Markdown Slide Deck
    md_slides = [
        "# " + s["title"] + "\n### " + s["subtitle"] + "\n\n" + "\n".join(f"- {b}" for b in s["bullets"])
        for s in slides_data
    ]
    md_content = "\n\n---\n\n".join(md_slides)
    with open("reports/presentation_slides.md", "w", encoding="utf-8") as f:
        f.write(md_content)
    print("Markdown Slide Deck saved to reports/presentation_slides.md")

if __name__ == "__main__":
    create_presentation()

