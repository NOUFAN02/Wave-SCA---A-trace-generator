# Waveform-Level Synthetic Power-Trace Generation for AES on ARM Cortex-M0

[![Architecture](https://img.shields.io/badge/Architecture-ARM%20Cortex--M0-blue.svg)](#)
[![Python](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)](#)
[![Cipher](https://img.shields.io/badge/Cipher-AES--128-orange.svg)](#)
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](#)

A research framework that **synthesises the continuous power waveform** of an ARM
Cortex-M0 running AES-128 directly from a firmware binary — no oscilloscope required.
The device is characterised once from measured traces; after that, any firmware on the
same device is emulated, its instructions are placed on a calibrated clock, and a full
ten-round power trace is generated as

```
v(t) = s(t) + d(t) + n(t)      (shared waveform + data leakage + noise)
```

Unlike instruction-level simulators such as **ELMO** and **ABBY**, which emit one leakage
value per instruction, this model reconstructs the full waveform, so it can be used both
to **evaluate where firmware leaks** and to **train data-efficient side-channel attacks**.

> Detailed status, numbers, and the list of superseded files live in
> **[docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md)**.

---

## 1. Key Results

All numbers are on held-out data for the device build (tiny-AES-c, gcc 7.2.1 `-Os`),
fixed key `CAFEBABEDEADBEAFCAFEBABEDEADBEAF`.

| What | Metric | ELMO | ABBY-style | **Ours** |
|------|--------|:----:|:----------:|:--------:|
| Waveform reconstruction, unseen rounds 2–10 | R² | 0.15 | 0.42 | **0.61** |
| Round-1 per-trace correlation (held-out) | r | 0.44 | 0.73 | **0.83** |

- **Leakage reproduction** — on 1,000 held-out traces, synthetic and real round-1 CPA
  peaks agree for all 16 bytes and all four operations (e.g. SubBytes 0.393 vs 0.408).
- **Cross-firmware** — the same calibrated model recovers the key from synthetic traces
  of five different builds (`-O0`..`-O3`, `-Os`); the device build matches the real-trace
  attack 16/16.
- **Data-efficient DL attack** — a simulator calibrated from only 500 real traces
  generates synthetic data that lets a neural network recover a key byte in ~150 traces,
  where 500 real traces alone fail; the benefit scales monotonically with simulator fidelity.

---

## 2. Repository Structure

```
.
├── framework/                 # Core library (importable package)
│   ├── paths.py               #   central project paths
│   ├── firmware/              #   Unicorn emulator + AES execution pipeline
│   ├── waveform/              #   full_trace_simulator, data_leakage_model, ...
│   ├── models/                #   AES, Hamming-weight/distance leakage models
│   ├── cpa/                   #   CPA engine, TVLA, statistical controls
│   └── evaluation/ reporting/ calibration/
├── scripts/                   # Reproducible experiment runners (run from repo root)
│   ├── simulator/             #   build_full_simulator, leakage_v2, profiled_attack_v2,
│   │                          #   augmentation_dlsca  (data-augmentation DL-SCA experiment)
│   ├── baseline/              #   ELMO (published coeffs) + ABBY-style baselines
│   ├── timing/ ablation/ build_id/ demo/ reporting/
├── dashboard/                 # Streamlit apps (live model comparison, firmware demo)
├── profiles/                  # Small pre-trained device profiles (*.npz) — tracked
├── reports/
│   └── mini_project_report/   # SoCSE LaTeX report (main.tex -> main.pdf) + figures
├── target_firmware/           # tiny-AES-c builds (.elf) for Cortex-M0
├── results/                   # Generated caches/plots (git-ignored) + JSON summaries
├── data/                      # Measured dataset — NOT in git (see data/README.md)
├── docs/                      # PROJECT_STATUS.md and methodology notes
├── tests/                     # Unit tests
├── requirements.txt
└── README.md
```

The 1.2 GB measured dataset and the large regenerable caches in `results/` are **not**
committed. See [`data/README.md`](data/README.md) for how to obtain/place the dataset.

---

## 3. Quickstart

```bash
pip install -r requirements.txt          # needs arm-none-eabi-gcc only to rebuild firmware
python -m unittest discover tests/        # sanity checks
```

All commands are run from the repository root. The scripts below need the dataset in
`data/` (see [`data/README.md`](data/README.md)).

**Core model — waveform + leakage:**
```bash
python scripts/timing/full_trace_model_v2.py          # shared waveform, rounds 2-10 R^2
python -u scripts/simulator/build_and_test_leakage_v2.py   # round-1 real vs synthetic CPA
python scripts/baseline/cycle_level_baseline.py       # ELMO / ABBY-style baselines
```

**Direction 1 — firmware leakage evaluation (interactive):**
```bash
python scripts/demo/precompute_firmware_demo.py --n 300 --n-real 1000
streamlit run dashboard/firmware_demo_app.py          # pick firmware -> trace -> leakage -> key
streamlit run dashboard/demo_app.py                   # ELMO/ABBY/ours live comparison
```

**Direction 2 — data-efficient attacks:**
```bash
python -u scripts/simulator/profiled_attack_v2.py     # template attack, synthetic vs real profiling
python -u scripts/simulator/augmentation_dlsca.py --phase all   # DL-SCA data augmentation
```

**Compile the report:**
```bash
cd reports/mini_project_report && latexmk -pdf main.tex
```

---

## 4. What the Project Delivers

- **The simulator** — the contribution: firmware binary → realistic full power trace,
  validated against real measurements and the ELMO/ABBY baselines.
- **Two demonstrated uses:**
  1. *Leakage evaluation* — localise where a firmware leaks and whether its key is
     recoverable, with no hardware (dashboard + cross-firmware study).
  2. *Data-efficient profiled / deep-learning attacks* — amplify a small set of real
     traces into an effective profiling set via synthetic augmentation.

Limitations are stated honestly in the report and in `docs/PROJECT_STATUS.md`: one
physical device, one key dataset; firmware without real traces is predicted, not validated.

---

## 5. License & Citation

Released under the [MIT License](LICENSE) — update the copyright holder in `LICENSE`.
Developed as an MSc project at the School of Computer Science and Engineering (SoCSE),
Kerala University of Digital Sciences, Innovation and Technology.
