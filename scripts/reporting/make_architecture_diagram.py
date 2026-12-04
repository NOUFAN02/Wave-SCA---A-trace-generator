"""
Render the simulator's architecture / data-flow diagram (reports/figures/architecture.png).
It shows the deterministic front end (emulator + timing) and the learned back end
(ridge-fitted pulse kernels for the shared waveform and the data leakage) feeding the
continuous-waveform synthesis equation.

Run from the project root:  python scripts/reporting/make_architecture_diagram.py
"""
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

C = {"det": "#dbeafe", "detE": "#1e40af", "learn": "#dcfce7", "learnE": "#166534",
     "out": "#fde68a", "outE": "#92400e", "data": "#f3e8ff", "dataE": "#6b21a8"}


def box(ax, x, y, w, h, text, fc, ec, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.02",
                                fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="#111")


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14,
                                 lw=1.3, color="#444", shrinkA=2, shrinkB=2))


def line(ax, x1, y1, x2, y2):
    """Connector segment without an arrowhead (for multi-segment routing)."""
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-",
                                 lw=1.3, color="#444", shrinkA=0, shrinkB=0))


fig, ax = plt.subplots(figsize=(12, 6.6))
ax.set_xlim(0, 12); ax.set_ylim(0, 6.6); ax.axis("off")

ax.text(0.1, 6.35, "Deterministic front end", fontsize=10, color=C["detE"], fontweight="bold")
ax.text(4.5, 6.35, "Learned back end  (ridge regression on measured traces)", fontsize=10,
        color=C["learnE"], fontweight="bold")

# inputs
box(ax, 0.1, 5.1, 1.9, 0.8, "Firmware binary\n(tiny-AES, gcc 7.2.1 -Os)", C["data"], C["dataE"], 8)
box(ax, 0.1, 4.0, 1.9, 0.8, "Plaintext P, key K", C["data"], C["dataE"], 8.5)

# front end
box(ax, 2.4, 5.1, 1.9, 0.8, "ARMv6-M emulator\n(Unicorn)", C["det"], C["detE"], 8.5)
box(ax, 2.4, 4.0, 1.9, 0.8, "Per-instruction\nfeatures x_{e,f}", C["det"], C["detE"], 8.5)
box(ax, 2.4, 2.9, 1.9, 0.8, "Timing model\np_e = off + spc·c_e", C["det"], C["detE"], 8.5)

# measured traces (training)
box(ax, 0.1, 2.0, 1.9, 0.9, "Measured traces\n(training split,\n1500 of 0–5999)", C["data"], C["dataE"], 8)

# learned kernels
box(ax, 4.8, 5.15, 2.6, 0.95, "Shared-waveform fit\nclock + per-mnemonic +\npipeline-context kernels  h", C["learn"], C["learnE"], 8.3)
box(ax, 4.8, 3.95, 2.6, 0.95, "Data-leakage fit\nkernels k_{g,f} per\n(mnemonic × switching feature)", C["learn"], C["learnE"], 8.3)
box(ax, 4.8, 2.9, 2.6, 0.7, "Noise fit\nσ, colouring filter κ", C["learn"], C["learnE"], 8.3)
ax.text(6.1, 2.55, "kernels = B·w,  w by ridge least squares", ha="center", fontsize=7.5, color="#555")

# synthesis
box(ax, 8.0, 3.95, 2.3, 2.15,
    "Waveform synthesis\n\n v(t) = s(t) + d(t) + n(t)\n\n stamp kernels at every\n p_e, convolve, sum",
    C["out"], C["outE"], 8.6)
box(ax, 8.3, 2.0, 1.7, 0.9, "Synthetic trace\n(any P, any firmware)", C["out"], C["outE"], 8.5)

# evaluation
box(ax, 10.6, 3.95, 1.3, 2.15, "Evaluation\n\nR²\nCPA / TVLA\nprofiled\nattack", C["data"], C["dataE"], 8.3)

# arrows front end
arrow(ax, 2.0, 5.5, 2.4, 5.5)
arrow(ax, 2.0, 4.4, 2.4, 4.4)
arrow(ax, 3.35, 5.1, 3.35, 4.8)       # emulator -> features
arrow(ax, 3.35, 4.0, 3.35, 3.7)       # features -> timing
# features/timing -> learned fits
arrow(ax, 4.3, 4.4, 4.8, 4.4)
arrow(ax, 4.3, 5.5, 4.8, 5.5)
arrow(ax, 4.3, 3.25, 4.8, 3.25)
# measured traces -> fits (routed through the clear gap, NOT across the front-end boxes)
line(ax, 2.0, 2.45, 4.65, 2.45)       # right, below the front-end boxes
line(ax, 4.65, 2.45, 4.65, 4.4)       # up through the gap between front end and back end
arrow(ax, 4.65, 4.4, 4.8, 4.4)        # into the data-leakage fit
# fits -> synthesis
arrow(ax, 7.4, 5.6, 8.0, 5.3)
arrow(ax, 7.4, 4.4, 8.0, 4.8)
arrow(ax, 7.4, 3.25, 8.0, 4.3)
# synthesis -> trace -> eval
arrow(ax, 9.15, 3.95, 9.15, 2.9)
arrow(ax, 10.3, 5.0, 10.6, 5.0)
arrow(ax, 10.0, 2.45, 10.9, 2.45); arrow(ax, 10.9, 2.45, 10.9, 3.95)

plt.tight_layout()
os.makedirs(os.path.join("reports", "figures"), exist_ok=True)
out = os.path.join("reports", "figures", "architecture.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
print("saved", out)
