# Data

| File | Content | Where |
|---|---|---|
| `windows.npz` | labels and conditions of the 10,089 windows (no signals) | participant record, will be released after publication of the paper |
| `splits.json` | training, validation and test participants of the five folds | in the repository |
| `hr_best_w40_s2.npz` | heart-rate spectra (`<radar>\|p4h`, `<radar>\|p6`, float16, 769 frequencies `fb` in Hz) and the estimates of every chain | `heart_rate_spectra.zip`, will be released after publication of the paper |
| `<radar>_w40_s2.npz`, `<radar>_w40_s2_best.npz` | IQ windows of all conditions and of the best case (0.5 m, facing, still) | will be released after publication of the paper |

**Participant records.** Files with one value per window or participant are not yet in the repository and will be released after publication of the paper: `data/windows.npz`, `results/*.npz`,
`results/hr_networks/*/preds.npz`, `results/networks/summary/classical_draws.npz`, and `dataset.json` and `hr_person.json` in
`results/rebuilt/figures/`. Steps that need them are skipped by `scripts/reproduce_all.sh`. Requests: see the contact in the main README.

Participants appear only as codes `S01`-`S17`. The recordings come from the TIM 2026 dataset
([`Camera-UWB_Radars-Fusion-VitalEstimation`](https://github.com/NguyenVanKhai2412/Camera-UWB_Radars-Fusion-VitalEstimation)).
Without the IQ windows, all tables and most figures can be rebuilt from the stored predictions and errors; the noise simulations and the
training cannot be repeated. [`radarnoise.data.synthetic_windows()`](../radarnoise/data.py) makes synthetic IQ windows for tests of the
degradation models and of the demodulation.

## Arrays of `windows.npz`

10,089 windows of 40 s (stride 2 s, 800 frames at 20 Hz) from 1,013 recordings. The row number is the window index used in all other files.

| Array | Description |
|---|---|
| `hr` | reference heart rate (bpm), finger PPG: 60 / median beat interval |
| `rr` | reference respiration rate (br/min): mean of `rr_depth` and `rr_ppg` where they differ by less than 3 br/min, otherwise `NaN` (53 % of the windows have a value) |
| `rr_depth`, `rr_ppg` | respiration rate from the depth camera and from the modulation of the PPG |
| `subject`, `rec`, `t0` | participant code, recording number, start of the window in the recording (s) |
| `distance`, `angle`, `activity`, `condition`, `repeat` | recording condition: 0.5 or 1.5 m, 0 or +-45 degrees, still or phone use |
| `best_case` | 0.5 m, facing, still (824 windows, 536 with `rr`) |
| `fold` | fold in which the participant is tested (0-4) |

The IQ files have the same rows and additionally `iq` (complex64, windows x 16 range bins x 800 frames), `disp` (displacement in mm),
`chest_k` (index of the chest bin), `rel_range` (m) and `beat_t` (PPG beat times, s).
