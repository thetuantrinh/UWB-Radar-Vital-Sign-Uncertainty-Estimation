# Trained networks

`networks.zip` (1.05 GB, will be released after publication of the paper) holds the weights of all networks behind the paper. `python scripts/unpack_release.py networks.zip`
puts the files in these places; [`checkpoints_manifest.json`](checkpoints_manifest.json) lists size and SHA-256 of each file.

| Files | Content | Trained on |
|---|---|---|
| `results/networks/none/<radar>_f<fold>/ens.pt` | list of 5 state dicts, `RadarUncertaintyNet`; the first one is also the MC-dropout network | clean windows (results of the main paper) |
| `results/networks/none/<radar>_f<fold>/der.pt` | list with 1 state dict, `RadarEvidentialNet` | clean windows (results of the main paper) |
| `results/networks/noise/...` | the same files | windows with random degradations (supplement) |
| `results/hr_networks/none_f<fold>/model.pt` | dict with `model` and `args`, `HRSpecNet` with 17 input channels | heart-rate spectra |
| `results/hr_networks/prior_f<fold>/model.pt` | the same with 18 input channels (one enrolment heart rate) | heart-rate spectra |

`<radar>` is `novelda`, `umain` or `fmcw`; `<fold>` is 0-4. Test, validation and training participants of each fold are in
[`data/splits.json`](../data/splits.json) and, with all settings and seeds, in `ens.json` and `der.json` next to the predictions
(`predictions.zip`). Use a network only on the test participants of its own fold.

## Respiration and heart-rate networks with uncertainty

Input: demodulated displacement in mm, `(B, 16 range bins, 800 frames at 20 Hz)`. The network divides it by its standard deviation and
passes the logarithm of this value on as an additional feature. Source: [`radarnoise/uncertainty_model.py`](../radarnoise/uncertainty_model.py).

| Step | Output |
|---|---|
| Convolution (kernel 7), batch norm, GELU | 64 x 800 |
| Five residual blocks of two convolutions (kernel 7); dilation 1, 2, 4, 8, 1; stride 1, 2, 2, 2, 2 | 64 x 800, 64 x 400, 128 x 200, 128 x 100, 256 x 50 |
| Attention pooling over time, one map for each vital sign | 256 for each |
| Head for each vital sign: linear 257 to 256, GELU, dropout, linear | Laplace (mean, scale) or normal-inverse-gamma (4 values) |

`RadarUncertaintyNet` has 1,425,222 parameters (dropout 0.2), `RadarEvidentialNet` 1,426,250 (dropout 0.1). Training: Laplace
beta-NLL with beta = 0.5, or the evidential loss with weight 0.01; total loss = heart rate + 0.6 x respiration rate; AdamW, learning
rate 0.001 with cosine decay to 0.00001, weight decay 0.0001, batch size 128, 20 epochs, last epoch used (no early stopping).

```python
import torch
from radarnoise.data import synthetic_windows
from radarnoise.demod import demodulate
from radarnoise.uncertainty_model import RadarUncertaintyNet

x = demodulate("novelda", torch.as_tensor(synthetic_windows("novelda", n=8)["iq"])).float()          # (8, 16, 800) mm
members = []
for state in torch.load("results/networks/none/novelda_f0/ens.pt", map_location="cpu"):
    members.append(RadarUncertaintyNet(k_bins=16, width=64, p_drop=0.2).eval())
    members[-1].load_state_dict(state)
with torch.no_grad():
    out = [m(x) for m in members]
mu, b = (torch.stack([o[k] for o in out]) for k in ("rr_mu", "rr_b"))                                # (5, 8)
rr = mu.mean(0)                                                                                      # br/min
aleatoric, epistemic = (2 * b**2).mean(0).sqrt(), mu.std(0)                                          # variance of Laplace: 2 b^2
total = (aleatoric**2 + epistemic**2).sqrt()
```

These intervals are not calibrated. The paper multiplies the total uncertainty by a conformal factor from the two validation participants
of the fold (`experiments/tabledata.py`, function `qhat`).

## Heart-rate network on spectra

`HRSpecNet` ([`radarnoise/hrnet.py`](../radarnoise/hrnet.py)) picks the cardiac peak from the spectra of the three radars and their mean
(chains `p4h` and `p6`, window and recording mean: 16 channels), on a grid of 769 frequencies from 36 to 180 bpm. Channel 17 is the
frequency, channel 18 (`prior`) a Gaussian around the enrolment heart rate. Eight residual blocks with kernel 9 and dilations 1-64;
330,945 or 331,009 parameters. The output is one logit per frequency; `decode` turns it into bpm.

```python
import numpy as np
import torch
from radarnoise.hrnet import HRSpecNet, build_inputs, decode, make_x

file = "data/hr_best_w40_s2.npz"                                                                     # heart_rate_spectra.zip
spectra, bpm = build_inputs(file, np.load(file)["rec"])                                              # (10089, 16, 769)
model = HRSpecNet(17).eval()
model.load_state_dict(torch.load("results/hr_networks/none_f0/model.pt", map_location="cpu")["model"])
test = np.load("results/hr_networks/none_f0/preds.npz")                                                          # windows of the test participants
with torch.no_grad():
    hr, confidence = decode(model(make_x(torch.as_tensor(spectra[test["index"][:8]]), bpm)), bpm)
```

The stored heart-rate predictions were made on a GPU in reduced precision (bfloat16). Rounded outputs have the same maximum at several
neighbouring frequencies, and the lowest one is used. In normal precision single predictions therefore differ slightly (all windows: median
0.15-0.16 bpm, 95 % below 0.71 bpm, a few by more than 5 bpm), but the MAE is the same: 7.94 instead of 7.94 bpm, and 4.60 instead of
4.61 bpm with the enrolment value. The tables of the paper use the stored predictions.

## Test errors on clean data (all conditions, 17 unseen participants)

| MAE | Novelda | UMAIN | FMCW |
|---|---|---|---|
| Respiration rate, ensemble / MC dropout / evidential (br/min) | 1.91 / 1.99 / 1.96 | 2.38 / 2.51 / 2.52 | 2.81 / 2.98 / 3.15 |
| Heart rate, ensemble / MC dropout / evidential (bpm) | 9.14 / 9.45 / 9.56 | 8.83 / 9.12 / 9.27 | 8.62 / 9.12 / 9.19 |

Constant (mean of the training participants): 3.21 br/min and 8.29 bpm. No network is better than this constant for heart rate from one
radar. `HRSpecNet` reaches 7.94 bpm, and 4.61 bpm with one enrolment value (the enrolment value alone: 5.01 bpm).

## Checksums of the training code

`ens.json` and `der.json` record the SHA-256 of the source files used for training. The training script was then
`revision_r2/train.py`; it is now `experiments/train.py`, in which only paths and a comment were changed, so its checksum differs from the
recorded one (last version before the move: `994c66864e4f06d98bf2dc16958920b7076c9b0e45af8e66303121bf1880654d`). The move did not change
the listed files in `radarnoise/`.
