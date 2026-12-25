# UWB-Radar-Vital-Sign-Uncertainty-Estimation

**Dual Uncertainty Quantification for Multi-Radar Respiration and Heart-Rate Estimation Under Controlled IQ-Level Degradations**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)

Code and results (**RadarNoiseBench**) of the paper. Three radars recorded 17 adults under
12 conditions: an **FMCW radar at 79 GHz** (TI AWR1243 + DCA1000) and two **IR-UWB radars** (Novelda, 7.25 GHz; UMAIN, 4.60 GHz).
Seventeen degradation models with 77 levels are applied to the complex slow-time IQ signal (16 range bins x 800 frames at 20 Hz)
before demodulation. A classical estimator with a signal-quality index is compared with MC dropout, deep ensembles and evidential
regression, on participants who were not used for training or calibration.

![Graphical abstract](assets/graphical_abstract.png)

The recordings come from the TIM 2026 multi-radar dataset
([`Camera-UWB_Radars-Fusion-VitalEstimation`](https://github.com/NguyenVanKhai2412/Camera-UWB_Radars-Fusion-VitalEstimation)).

---

## Main results

Respiration rate (RR) is compared with a concordant but indirect reference (depth camera and finger PPG agree within 3 br/min). It
exists for 53 % of all windows and 65 % of the best-case windows. All degradation levels are simulated stress levels, not measured
hardware limits.

| RR, all conditions, 17 unseen participants | Novelda | UMAIN | FMCW |
|---|---|---|---|
| Classical estimator, MAE (br/min) | 1.78 | 2.56 | 3.65 |
| Deep ensemble, MAE (br/min) | 1.91 | 2.38 | 2.81 |
| Constant (training mean), MAE (br/min) | 3.21 | 3.21 | 3.21 |
| Classical estimator, best case (0.5 m, facing, still) | 0.84 | 1.14 | 2.84 |

- **Largest errors:** breathing-band vibration and phase drift, followed by common-mode body motion and gain drift.
- **Uncertainty on clean UWB data:** the classical signal-quality index ranked errors similarly to or better than the ensemble on the
  tested measures, but its 95 % intervals were 31-49 % wider.
- **Missed degradations:** on UWB, both approaches flagged phase drift and missed breathing-band vibration and gain drift. Coverage of
  the ensemble intervals fell from 96 % to 57 % under 3-mm vibration (best case, mean of the three radars).
- **Heart rate:** the radar-only chain had an MAE of 7.61 bpm and the population mean 8.29 bpm; the evaluated methods did not
  demonstrate reliable heart-rate estimation in this cohort. One labelled enrolment window lowers the MAE to 4.37 bpm.

Classical RR and HR errors against the level of each degradation (every estimator: [`results/REPORT.md`](results/REPORT.md)):

![RR degradation curves](assets/degradation_rr.png)
![HR degradation curves](assets/degradation_hr.png)

---

## Repository structure

```
radarnoise/     Python package: degradation models, demodulation, classical estimators, heart-rate chain, networks
experiments/    training, evaluation, tables and figures of the paper
scripts/        reproduce_all.sh, checks of the signal processing, heart-rate selection, unpacking of release archives
examples/       quick start on synthetic signals
tests/          fast tests on synthetic signals
data/           participants of each fold; description of the data files
results/        aggregate results, rebuilt tables and figures, logs of the heart-rate networks
reference/      tables and figures as printed in the paper, used for the comparison
docs/           reproduction guide, description and checksums of the trained networks
```

## Availability

| Part | Where | Status |
|---|---|---|
| Code, folds, aggregate results, printed tables and figures | this repository | Available |
| Predictions, settings and training logs of the networks | `predictions.zip` (264 MB) | Will be released after publication of the paper |
| Trained networks | `networks.zip` (1.05 GB) | Will be released after publication of the paper |
| Heart-rate spectra | `heart_rate_spectra.zip` (98 MB) | Will be released after publication of the paper |
| Labels, conditions and stored estimates of every window (participant records) | [`data/README.md`](data/README.md) | Will be released after publication of the paper |
| IQ windows | [`data/README.md`](data/README.md) | Will be released after publication of the paper |

Participants appear only as codes `S01`-`S17`.

### Structure of the archives (released after publication of the paper)

The files are shown at the places where `scripts/unpack_release.py` puts them. `<radar>` is `novelda`, `umain` or `fmcw`; `<k>` is the test
fold, 0-4. `none` holds the networks trained on clean windows (main results), `noise` those trained with random degradations.

**`predictions.zip`**: 30 runs (2 trainings x 3 radars x 5 folds)

```
results/networks/
└── {none,noise}/<radar>_f<k>/
    ├── pred.npz                           every prediction on the validation, test and degraded windows
    ├── ens.json, der.json                 settings, seeds, participants, checksums, epoch log
    ├── eval.json                          settings and check of the prediction step
    ├── ens_epochs.csv, der_epochs.csv     losses and errors of every epoch
    └── ens_steps.csv, der_steps.csv       loss and learning rate of every batch
```

`<set>` is `val`, `test`, `best` (best-case test windows) or `noise:<degradation>:<level>`; `<method>` is `ens`, `mc` or `der`; `<vital>` is
`rr` or `hr`; N is the number of windows.

| Array in `pred.npz` | Content |
|---|---|
| `idx\|val`, `idx\|test`, `idx\|best` | window numbers of these sets |
| `const\|<vital>\|mean`, `median` | constant predictions from the training participants |
| `<set>\|<method>\|<vital>\|pred`, `ale`, `epi` | estimate, aleatoric and epistemic uncertainty |
| `raw\|<set>\|ens\|<vital>` (2, 5, N) | Laplace location and scale of the five ensemble members |
| `raw\|<set>\|mc\|<vital>` (2, 20, N) | the same for each of the 20 MC-dropout passes |
| `raw\|<set>\|der\|<vital>` (4, N) | evidential parameters gamma, nu, alpha, beta |
| `<set>\|cls\|rr\|pred`, `snr` | classical estimate and its SNR (signal-quality index: 1/SNR) |

**`networks.zip`**: 70 files with 190 networks; size and SHA-256 of each file in
[`docs/checkpoints_manifest.json`](docs/checkpoints_manifest.json), architecture and loading example in [`docs/CHECKPOINTS.md`](docs/CHECKPOINTS.md)

```
results/
├── networks/{none,noise}/<radar>_f<k>/
│   ├── ens.pt                             deep ensemble, 5 networks (the first is also the MC-dropout network)
│   └── der.pt                             evidential network
└── hr_networks/{none,prior}_f<k>/
    └── model.pt                           HRSpecNet without / with one enrolment heart rate
```

**`heart_rate_spectra.zip`**

```
data/
└── hr_best_w40_s2.npz
    ├── <radar>|p4h, <radar>|p6            spectra of the two heart-rate chains, 10,089 windows x 769 frequencies, float16
    ├── fused|p4h, fused|p6                mean of the three radars
    ├── fb                                 frequencies (Hz)
    ├── hr_*, q_*                          estimates and peak prominence of the chains
    ├── split                              0 training, 1 validation, 2 test; 10,089 windows x 5 folds
    └── hr, rr, subject, rec, ...          labels, participant code and recording condition of every window
```

## Quick start

```bash
git clone https://github.com/thetuantrinh/UWB-Radar-Vital-Sign-Uncertainty-Estimation.git
cd UWB-Radar-Vital-Sign-Uncertainty-Estimation
pip install -e ".[dev]"
python -m pytest                            # CPU, synthetic signals
```

### 1. Rebuild the tables and figures of the paper

```bash
python scripts/unpack_release.py predictions.zip networks.zip heart_rate_spectra.zip    # after publication
bash scripts/reproduce_all.sh                                                           # results in reproduce_out/new, one log per step
```

The script compares every rebuilt table row and figure with the printed ones, and skips the steps whose data are missing. With this
repository alone it checks the signal processing and rebuilds the table of radar-specific sensitivity; every other table needs
the archives and the participant records, which will be released after publication of the paper. Details: [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

### 2. Try the degradation models on synthetic signals (no download)

```bash
python examples/quickstart.py --radar novelda --noise body_motion --level 2.0
python scripts/check_pipeline.py            # all 17 models and 77 levels on the three radars
python scripts/check_demod.py               # PyTorch demodulation against the NumPy reference
```

### 3. Apply a degradation in Python

```python
import torch
from radarnoise.constants import FS_OUT, RADARS
from radarnoise.data import synthetic_windows
from radarnoise.demod import demodulate
from radarnoise.estimators import estimate
from radarnoise.noise import apply

# 1. Load or generate complex slow-time IQ windows: (B, 16 range bins, 800 frames @ 20 Hz)
W = synthetic_windows("novelda", n=32)
z = torch.as_tensor(W["iq"])
k0 = torch.as_tensor(W["chest_k"])

# 2. Inject 0 dB SNR thermal noise (or any of the 17 degradations) BEFORE demodulation
ctx = dict(k0=k0, lam=RADARS["novelda"]["wavelength_m"], fs=FS_OUT)
z_noisy = apply("thermal", z, level=0, g=torch.Generator().manual_seed(0), ctx=ctx)

# 3. Demodulate IQ -> chest displacement (mm) and estimate RR / HR
disp_mm = demodulate("novelda", z_noisy)          # (32, 16, 800) mm
preds = estimate(disp_mm.float(), FS_OUT, k0)     # {'rr_fft_snr', 'hr_fft_snr', ...}
```

---

## Degradation models (`radarnoise/noise.py`)

All 17 impairments (77 severity levels, plus 3 observation window lengths in `survey.py`) are applied directly to the complex slow-time matrix $Z \in \mathbb{C}^{B \times 16 \times L}$ **before** demodulation. Noise powers are anchored to each window's dynamic chest-bin power $P = \operatorname{mean}_t |z_{k_0}(t) - \bar{z}_{k_0}|^2$:

| Family | Degradation (`NOISES` key) | Severity Levels (Mild → Severe) | Physical Mechanism |
|---|---|---|---|
| **Receiver** | `thermal` | `20, 10, 5, 0, -5, -10` dB SNR | Additive circular complex Gaussian receiver noise |
| | `quantization` | `12, 10, 8, 6, 4` bits | Uniform mid-tread ADC quantization on I and Q |
| | `impulsive` | `0.001, 0.003, 0.01, 0.03, 0.1` /frame | Broadband EMI spikes ($10\sqrt{P}$) at Bernoulli frames |
| | `interference` | `20, 10, 0, -10` dB SIR | Co-channel complex sinusoid with random Doppler in $[-3, 3]\text{ Hz}$ |
| **Oscillator** | `phase_noise` | `0.01, 0.03, 0.1, 0.3, 1.0` $\text{rad}/\sqrt{\text{s}}$ | Wiener random-walk phase drift common across bins |
| | `iq_imbalance` | `0.05, 0.1, 0.2, 0.3, 0.5` | Quadrature gain/phase mismatch $\varepsilon$ + complex DC offset |
| | `gain_drift` | `0.05, 0.1, 0.2, 0.5` rel. std | Slow AGC amplitude modulation in $[0.01, 0.3]\text{ Hz}$ |
| **Timing** | `frame_loss` | `0.01, 0.05, 0.1, 0.2, 0.4` fraction | Burst packet drops (5 frames) with zero-order hold |
| | `timing_jitter` | `2, 5, 10, 20` ms | Random per-frame sampling-instant jitter |
| | `clock_drift` | `0.5, 1, 2, 5` % | Frame clock rate skew $\pm\delta\%$ |
| **Scene** | `static_clutter` | `0, 10, 20, 30, 40` dB over $P$ | Strong stationary reflector per range bin |
| | `moving_clutter` | `0.1, 0.3, 1, 3` amp. ratio | Secondary moving scatterer ($2\text{ mm}$ std in $[0.05, 1]\text{ Hz}$) |
| | `multipath` | `0.1, 0.3, 0.5, 0.8` echo ratio | Delayed dynamic echo ($0.1\text{–}0.5\text{ s}$) with random phase |
| | `range_offset` | `1, 2, 4, 8` bins | Target shifted off the assumed chest bin $k_0$ |
| **Subject** | `body_motion` | `0.2, 0.5, 1, 2, 5` mm | Postural drift ($<0.3\text{ Hz}$) + Poisson jerks |
| | `vibration_hr` | `0.01, 0.03, 0.1, 0.3` mm | Platform vibration inside cardiac band ($0.8\text{–}2.5\text{ Hz}$) |
| | `vibration_rr` | `0.1, 0.3, 1, 3` mm | Platform vibration inside breathing band ($0.15\text{–}0.5\text{ Hz}$) |
| **Observation** | `crop` *(in `survey.py`)* | `30, 20, 10` s | Reduced observation window length (from 40 s) |

---

## Citation and licence

Please cite the paper; [`CITATION.cff`](CITATION.cff) holds the reference.
The code is under the MIT licence ([`LICENSE`](LICENSE)).

## Contact
**Minhhuy Le** (`huy.leminh@phenikaa-uni.edu.vn`)
- Faculty of Electrical and Electronic Engineering & Intelligent Communication System Laboratory (ICSLab), Phenikaa University, Hanoi, Vietnam.
