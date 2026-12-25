"""Training pipeline for RadarUncertaintyNet:
- Multi-task joint HR and RR estimation
- Heteroscedastic calibrated Laplace beta-NLL loss
- Dynamic slow-time IQ noise augmentation
- Subject-disjoint cross-validation
"""
import os
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import FS_OUT, RADARS
from .data import load, split
from .demod import demodulate
from .noise import random_noise
from .uncertainty_model import RadarUncertaintyNet


def laplace_beta_nll(y, mu, b, beta=0.5):
    """Proper scoring rule: calibrated Laplace NLL with beta-variance discounting."""
    mask = torch.isfinite(y)
    if not mask.any():
        return torch.tensor(0.0, device=mu.device, requires_grad=True)
    y_m, mu_m, b_m = y[mask], mu[mask], b[mask]
    nll = torch.abs(y_m - mu_m) / b_m + torch.log(2.0 * b_m)
    if beta > 0:
        weight = (b_m.detach()) ** beta
        return (nll * weight).mean()
    return nll.mean()


def batches(idx, bs, shuffle=True, rng=None):
    if shuffle and rng is not None:
        idx = rng.permutation(idx)
    for s in range(0, len(idx), bs):
        if shuffle and len(idx) - s < bs // 2:
            break
        yield idx[s:s + bs]


def prepare_inputs(radar, G, j, aug=False, gen=None):
    z = G["iq"][j]
    if aug:
        ctx = dict(k0=G["chest_k"][j], lam=RADARS[radar]["wavelength_m"], fs=FS_OUT)
        z = random_noise(z, gen, ctx)
        z = z * torch.exp(1j * 2 * np.pi * torch.rand((len(z), 1, 1), generator=gen, device=z.device))
    d = demodulate(radar, z)
    return torch.nan_to_num(d.float(), 0.0)


@torch.no_grad()
def evaluate_validation(model, radar, G, va_idx, bs=128):
    model.eval()
    all_hr_mu, all_hr_b = [], []
    all_rr_mu, all_rr_b = [], []
    for j in batches(va_idx, bs, shuffle=False):
        batch_t = torch.as_tensor(j, device=G["iq"].device)
        disp = prepare_inputs(radar, G, batch_t, aug=False)
        out = model(disp)
        all_hr_mu.append(out["hr_mu"].cpu())
        all_hr_b.append(out["hr_b"].cpu())
        all_rr_mu.append(out["rr_mu"].cpu())
        all_rr_b.append(out["rr_b"].cpu())

    hr_mu = torch.cat(all_hr_mu).numpy()
    hr_b = torch.cat(all_hr_b).numpy()
    rr_mu = torch.cat(all_rr_mu).numpy()
    rr_b = torch.cat(all_rr_b).numpy()

    y_hr = G["hr"][va_idx].cpu().numpy()
    y_rr = G["rr"][va_idx].cpu().numpy()

    hr_mae = float(np.mean(np.abs(hr_mu - y_hr)))
    rr_ok = np.isfinite(y_rr)
    rr_mae = float(np.mean(np.abs(rr_mu[rr_ok] - y_rr[rr_ok]))) if rr_ok.any() else float("nan")

    return {
        "val_hr_mae": hr_mae,
        "val_rr_mae": rr_mae,
        "val_hr_mean_b": float(np.mean(hr_b)),
        "val_rr_mean_b": float(np.mean(rr_b))
    }


def train_uncertainty_model(radar="novelda", data_path="data/{radar}_w40_s2_best.npz",
                            fold=0, train_cond="best", epochs=20, batch_size=64,
                            lr=1e-3, aug=True, device=None, out_dir=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training RadarUncertaintyNet on radar={radar}, device={device}, fold={fold}, aug={aug}")

    W = load(radar, data_path)
    tr, va, te = split(W, fold=fold, train_cond=train_cond)
    print(f"Dataset split: Train={len(tr)}, Val={len(va)}, Test={len(te)}")

    dev = torch.device(device)
    G = dict(
        iq=torch.as_tensor(W["iq"], device=dev),
        chest_k=torch.as_tensor(W["chest_k"].astype(np.int64), device=dev),
        hr=torch.as_tensor(W["hr"], dtype=torch.float32, device=dev),
        rr=torch.as_tensor(W["rr"], dtype=torch.float32, device=dev)
    )

    model = RadarUncertaintyNet(k_bins=16, width=64, p_drop=0.2).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    rng = np.random.RandomState(42)
    gen = torch.Generator(device=dev)
    gen.manual_seed(42)

    if out_dir is None:
        out_dir = f"runs_uncertainty/{radar}_f{fold}"
    os.makedirs(out_dir, exist_ok=True)

    best_loss = float("inf")
    best_weights_path = os.path.join(out_dir, "best_model.pt")
    history = []

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tot_loss, n_batches = 0.0, 0

        for j in batches(tr, batch_size, shuffle=True, rng=rng):
            batch_t = torch.as_tensor(j, device=dev)
            disp = prepare_inputs(radar, G, batch_t, aug=aug, gen=gen)

            out = model(disp)
            loss_hr = laplace_beta_nll(G["hr"][batch_t], out["hr_mu"], out["hr_b"], beta=0.5)
            loss_rr = laplace_beta_nll(G["rr"][batch_t], out["rr_mu"], out["rr_b"], beta=0.5)
            loss = loss_hr + 0.6 * loss_rr

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            tot_loss += loss.item()
            n_batches += 1

        scheduler.step()
        train_loss = tot_loss / max(1, n_batches)
        val_metrics = evaluate_validation(model, radar, G, va, bs=batch_size * 2)
        val_score = val_metrics["val_hr_mae"] + 0.5 * (val_metrics["val_rr_mae"] if not np.isnan(val_metrics["val_rr_mae"]) else 2.0)
        dur = time.time() - t0

        log_row = {
            "epoch": ep,
            "train_loss": train_loss,
            "val_hr_mae": val_metrics["val_hr_mae"],
            "val_rr_mae": val_metrics["val_rr_mae"],
            "val_hr_b": val_metrics["val_hr_mean_b"],
            "time_s": dur
        }
        history.append(log_row)

        if val_score < best_loss:
            best_loss = val_score
            torch.save({
                "epoch": ep,
                "model_state_dict": model.state_dict(),
                "val_metrics": val_metrics,
                "setup": dict(radar=radar, fold=fold, epochs=epochs)
            }, best_weights_path)
            saved_flag = "*"
        else:
            saved_flag = " "

        print(f"Epoch {ep:02d}/{epochs:02d} [{dur:4.1f}s]{saved_flag} | "
              f"Loss: {train_loss:6.3f} | Val HR MAE: {val_metrics['val_hr_mae']:5.2f} bpm | "
              f"Val RR MAE: {val_metrics['val_rr_mae']:5.2f} br/min | HR b: {val_metrics['val_hr_mean_b']:4.2f}", flush=True)

    print(f"\nTraining complete! Best checkpoint saved to: {best_weights_path}")
    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    best_ckpt = torch.load(best_weights_path, map_location=dev)
    model.load_state_dict(best_ckpt["model_state_dict"])
    return model, history, W, te
