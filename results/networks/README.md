# Logs and results of the networks

Folders: `none/` = trained on clean windows (main results), `noise/` = noise-augmented training (ablation);
`<radar>_f<k>/` = one radar and test fold. Participants appear only as S01-S17.

| File | One row / content |
|---|---|
| `<run>/ens_steps.csv`, `der_steps.csv` | batch: loss, loss_rr, loss_hr of each network, lr, grad_norm, skipped (FP16 scaling) |
| `<run>/ens_epochs.csv`, `der_epochs.csv` | epoch: `running_*` (training batches, dropout on), `train_*` and `val_*` (clean windows, dropout off) |
| `<run>/ens.pt`, `der.pt`, `ens.json`, `der.json` | weights; settings, seeds, participants, hashes, epoch log |
| `<run>/pred.npz` | every prediction, with the raw network outputs (layout: header of `evaluate.py`) |
| `summary/epochs.csv`, `summary/steps.csv` | the logs of all runs in one table (keys: aug, radar, fold, kind) |
| `summary/metrics_fold.csv`, `metrics_pooled.csv` | metrics per fold / all folds, for every method, vital sign and degradation level |
| `summary/metrics_person.csv` | clean test metrics per participant |
| `summary/windows.csv` | labels, condition and fold role of each window; row number = index in `pred.npz` |
| `summary/paper_numbers.json`, `exact_intervals.json` | summary numbers of the paper; raw intervals from the exact distributions |
| `leakage_<radar>.csv`, `_bins.csv`, `.npz` | measured against predicted leakage per level of gain drift, phase drift, vibration and body motion, per predicted size, per window |

- kind: `ens` = 5 Laplace networks (columns `_0`..`_4`; network 0 is also the MC-dropout model), `der` = evidential network.
- method: ens, mc, der, cls (classical + SQI), mean and median (constants from the training participants).
- set: val, test (clean, all conditions), best (clean, best case), `noise:<degradation>:<level>` (best case).
- loss = loss_hr + 0.6 loss_rr (beta-NLL for ens, evidential loss for der): compare losses within one kind only.
  `nll_*` in the epoch logs is the likelihood of single networks; `nll` in the metric tables is that of the full
  predictive distribution (Laplace mixture or Student-t).
- cover_raw: 1.96 sigma; cover_conf, width_conf: conformal, calibrated on the fold's own validation participants;
  kept, mae_kept: alert threshold from the same participants. Units: br/min (rr), bpm (hr).
- Validation values are only recorded: no early stopping or model selection. Test data are not used during training, so
  there is no test curve per epoch.

`python experiments/metrics.py` rebuilds `summary/` at any time.
