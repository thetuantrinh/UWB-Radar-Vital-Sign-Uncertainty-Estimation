# RadarNoiseBench — Reproduction Guide

How to rebuild the tables and figures of the IEEE J-ERM paper (revision R2) from the saved predictions, how to simulate the
degradations again, and how to train the networks again.

---

## Quick start

```bash
# in the repository folder; first: python scripts/unpack_release.py predictions.zip heart_rate_spectra.zip
bash scripts/reproduce_all.sh            # CPU, about 5 min; results in reproduce_out/
```

The script rebuilds the tables and figures, looks for every rebuilt table row in the printed tables and compares the figures with the
printed ones (both in `reference/`). Each step ends with `ok`, `FAILED` or `skipped`; the output of each step is in
`reproduce_out/logs/`. It does not change `data/`, `results/` or `reference/`.

The three archives, the participant records and the IQ windows will be released after publication of the paper; see the main README.
What can be rebuilt depends on the files that are present; other steps are skipped:

| Files | Rebuilt |
|---|---|
| repository alone | checks of the signal processing; radar-specific sensitivity (Table S23) |
| and the participant records (see [`../data/README.md`](../data/README.md)) | tables of the classical estimators and noise draws; Figs. 5 and S2 |
| and `predictions.zip` | all tables and figures of the networks |
| and `heart_rate_spectra.zip` | heart-rate table (Table III), Fig. S9 |
| and the IQ windows (released after publication, see `data/README.md`) | Figs. 3, 6, S1 and S3; `--full`; `--train` |

| Command | What is computed again | Time |
|---|---|---|
| `bash scripts/reproduce_all.sh` | tables and figures, from saved predictions and stored noise draws | about 5 min, CPU |
| `... --full` | also every additional noise draw of the classical estimators (needs the IQ windows) | several hours, CPU |
| `R2_OUT=/new/folder ... --train` | also all networks (15 runs on clean windows, 15 with noise augmentation) and the leakage test (needs the IQ windows) | about 3 h, GPU |

A folder can be given as first argument (`reproduce_all.sh DIR --full`). A stopped `--full` or `--train` run continues where it stopped.
Networks trained again differ slightly from the published ones, so `check_paper` then lists rows that differ.

---

## 1. System Overview & Benchmark Scope

**RadarNoiseBench** benchmarks contactless physiological vital-sign estimation (respiration rate $\text{RR}$ and heart rate $\text{HR}$) and dual uncertainty quantification ($\sigma_{\text{ale}}$ and $\sigma_{\text{epi}}$) under physical IQ-level degradations across three radar architectures:
1. **FMCW 79 GHz** (TI AWR1243 + DCA1000, $\lambda = 3.8\text{ mm}$, 16 range bins, 20 fps)
2. **Novelda 7.25 GHz IR-UWB** ($\lambda = 41.4\text{ mm}$, 16 range bins, 20 fps)
3. **UMAIN 4.60 GHz IR-UWB** ($\lambda = 65.2\text{ mm}$, 16 range bins, 20 fps)

Signals are acquired across **17 adult subjects**, **12 recording conditions** (0.5 m / 1.5 m distance $\times$ facing / $\pm 45^\circ$ angle $\times$ still / phone-use activity), 1,013 recordings, and **10,089 synchronized 40-second windows** (stride 2 s, 800 frames @ 20 Hz) per radar.

All evaluations follow **strictly subject-disjoint 5-fold cross-validation** (`folds 0..4`), ensuring test subjects are never seen during training or calibration.

---

## 2. Environment Setup

### 2.1 Dependencies
Recommended environment: Linux (Ubuntu 20.04/22.04 or Google Colab) with Python 3.10+.

```bash
pip install -r requirements.txt
pip install pymupdf          # optional: comparison of the figures
# for the agreement figure (Fig. S4): apt install texlive-latex-extra poppler-utils
```

### 2.2 Hardware Requirements
- **CPU (Any standard x86_64 CPU)**: Sufficient for **>90%** of the repository:
  - Synthetic and preprocessed window loading
  - Demodulation and signal quality checks
  - Classical noise survey and degradation report generation
  - Cardiac processing chains (`p6`/`p4h`), quality gating, and personalized enrolment rule evaluation
  - All analyses of the revised paper (`experiments/`)
  - Figure generation
- **GPU (NVIDIA T4 or better)**: needed only to train the networks again (`experiments/run_all.py`, `radarnoise.train_hr`).

---

## 3. The steps one by one

All commands run from the project folder. `DIR` is any output folder; `R2_CACHE` (default `/tmp/radarnoise_r2_cache`) holds temporary files.

| Script (`experiments/`) | Output | Time |
|---|---|---|
| `prepare.py meta` | window list, read by the scripts below (cache) | 7 s |
| `prepare.py novelda` (also `umain`, `fmcw`) | demodulated signals for training (cache; `run_all.py` calls it) | 1 min |
| `run_all.py` | trained networks and predictions, `results/networks/` | 3 h, GPU |
| `metrics.py`, `paper_numbers.py`, `exact_intervals.py` | numbers in `results/networks/summary/` | 1-2 min each |
| `tables.py --out DIR --cache FILE` | tables that depend on the networks | 1 min |
| `figures.py --out DIR --cache FILE` | figures that depend on the networks | 1 min |
| `hr_table.py --out DIR` | heart-rate table (Table III) | 20 s |
| `classical_tables.py --out DIR` | tables of the classical estimators, from `results/survey_*.npz` | 10 s |
| `classical_draws.py --table --out DIR` | tables with several noise draws, from `results/networks/summary/classical_draws.npz` | 10 s |
| `classical_draws.py --run RADAR --set seeds\|paired\|body\|clutter` | simulates these draws again | hours |
| `classical_figures.py --out DIR` | RR curves, example waveforms | 40 s |
| `extra_figures.py --out DIR` | dataset, degradation gallery, heatmap, leakage ratio, HR per participant | 30 s |
| `mechanism.py --out DIR --run ...`, then `--table` | radar-specific sensitivity, native SNR | 45 s per column |
| `leakage.py --radar novelda` (also `umain`) | range of validity of the leakage model (Table S21, three noise draws per level), `results/networks/leakage_*.csv` | 20 min |
| `check_paper.py --new DIR` | looks for every rebuilt table row in the paper | 1 s |
| `check_extra.py --new DIR`, `check_rebuilt.py --new DIR` | compares curves and points with the printed figures (pymupdf) | 10 s |

Not drawn by a script: the photograph of the set-up, the network diagram, panels 1-4 of the workflow figure and the three
heart-rate chain panels of the agreement figure. Taken over from earlier training runs, and labelled so in the paper: the further
training seeds and the fast-time networks.

The noise seeds of the first two versions of the paper could not be recovered for two parts: the lower part of the paired comparison and the
static-clutter test. The revised paper prints the values of the new, documented seeds (`classical_draws.py`).

Rebuilding the inputs (only needed to start again from the recordings):

```bash
python3 -m radarnoise.survey --radar novelda --test-cond best --device cpu --models none                # also umain, fmcw
python3 -m radarnoise.survey --radar novelda --test-cond all --only-clean --device cpu --models none    # also umain, fmcw
python3 -m scripts.build_hr_best --device cpu                                                           # data/hr_best_w40_s2.npz
```

These three commands need the IQ windows.

---

## 4. Trained networks

Files, architecture, training settings and examples: [`CHECKPOINTS.md`](CHECKPOINTS.md).

---

## 5. Reference values

Values of the revised paper; all are recomputed by `scripts/reproduce_all.sh`.

### 5.1 Classical estimators, clean best-case windows (824 windows; 536 with an RR label)
| | Novelda 7.25 GHz | UMAIN 4.60 GHz | FMCW 79 GHz | Constant (training mean) |
|---|---|---|---|---|
| RR MAE, `rr_fft_snr` (br/min) | 0.84 | 1.14 | 2.84 | 2.74 |
| HR MAE, best variant of each radar (bpm) | 14.60 | 18.95 | 16.42 | 8.35 |

### 5.2 Networks on clean data (17 unseen participants, all conditions, RR in br/min)
| | Novelda | UMAIN | FMCW |
|---|---|---|---|
| Deep ensemble, MAE | 1.91 | 2.38 | 2.81 |
| Classical estimator + signal-quality index, MAE | 1.78 | 2.56 | 3.65 |
| Constant (training mean), MAE | 3.21 | 3.21 | 3.21 |
| Deep ensemble, coverage of the conformal 95 % intervals | 0.91 | 0.92 | 0.88 |
| Deep ensemble, rank correlation of uncertainty and error | 0.53 | 0.45 | 0.23 |

### 5.3 Heart rate (all conditions, 10,089 windows)
| Method | MAE (bpm) |
|---|---|
| Constant (training mean) | 8.29 |
| Fused `p6` chain, recording mean + gate | 7.61 |
| `HRSpecNet` | 7.94 |
| Enrolment value alone (one label of another recording of the person) | 5.01 |
| Enrolment rule, nested | 4.37 |
| `HRSpecNet` + prior | 4.61 |
