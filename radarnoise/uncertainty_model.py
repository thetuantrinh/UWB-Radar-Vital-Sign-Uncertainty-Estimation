"""Comprehensive Uncertainty Quantification Models for Radar Vital Sign Estimation:
1. Monte Carlo Dropout (MC-Dropout) + Heteroscedastic Laplace
2. Deep Ensemble (M diverse sub-networks)
3. Deep Evidential Regression (DER: Normal-Inverse-Gamma parameterization)
4. Split Conformal Prediction Calibrator
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------------------------------------------------------------------------------
# Core Dilated Convolution Backbone
# -------------------------------------------------------------------------------------------------
class DilatedConvBlock(nn.Module):
    def __init__(self, c_in, c_out, stride=1, dilation=1, p_drop=0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(c_in, c_out, kernel_size=7, stride=stride,
                               padding=3 * dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.drop = nn.Dropout(p_drop)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel_size=7, stride=1,
                               padding=3, dilation=1, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.skip = (nn.Conv1d(c_in, c_out, kernel_size=1, stride=stride, bias=False)
                     if (c_in != c_out or stride != 1) else nn.Identity())

    def forward(self, x):
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        return F.gelu(h + self.skip(x)[..., :h.shape[-1]])


class RadarBackbone(nn.Module):
    def __init__(self, k_bins=16, width=64, p_drop=0.2):
        super().__init__()
        w = width
        self.stem = nn.Sequential(
            nn.Conv1d(k_bins, w, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(w),
            nn.GELU()
        )
        self.blocks = nn.Sequential(
            DilatedConvBlock(w, w, stride=1, dilation=1, p_drop=p_drop),
            DilatedConvBlock(w, w, stride=2, dilation=2, p_drop=p_drop),
            DilatedConvBlock(w, 2 * w, stride=2, dilation=4, p_drop=p_drop),
            DilatedConvBlock(2 * w, 2 * w, stride=2, dilation=8, p_drop=p_drop),
            DilatedConvBlock(2 * w, 4 * w, stride=2, dilation=1, p_drop=p_drop)
        )
        d = 4 * w
        self.att_pool = nn.Sequential(
            nn.Conv1d(d, d // 4, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(d // 4, 2, kernel_size=1)
        )

    def forward(self, disp):
        std = disp.std(dim=(-1, -2), keepdim=True) + 1e-6
        x = disp / std
        feat = self.blocks(self.stem(x))
        att = self.att_pool(feat).softmax(dim=-1)
        pooled = torch.einsum("bdt,bkt->bkd", feat, att)
        log_energy = torch.log(std[:, 0])
        return pooled, log_energy


# -------------------------------------------------------------------------------------------------
# 1. MC-Dropout + Heteroscedastic Laplace Model
# -------------------------------------------------------------------------------------------------
class RadarUncertaintyNet(nn.Module):
    """MC-Dropout Model: Heteroscedastic Laplace distribution with stochastic sampling."""
    def __init__(self, k_bins=16, width=64, p_drop=0.2):
        super().__init__()
        self.backbone = RadarBackbone(k_bins, width, p_drop)
        d = 4 * width
        self.drop = nn.Dropout(p_drop)
        self.rr_head = nn.Sequential(
            nn.Linear(d + 1, d), nn.GELU(), nn.Dropout(p_drop), nn.Linear(d, 2)
        )
        self.hr_head = nn.Sequential(
            nn.Linear(d + 1, d), nn.GELU(), nn.Dropout(p_drop), nn.Linear(d, 2)
        )

    def _forward_single(self, disp):
        pooled, log_e = self.backbone(disp)
        rr_in = self.drop(torch.cat([pooled[:, 0], log_e], dim=-1))
        rr_o = self.rr_head(rr_in)
        mu_rr = 15.0 + 6.0 * rr_o[:, 0]
        b_rr = F.softplus(rr_o[:, 1]) + 0.2

        hr_in = self.drop(torch.cat([pooled[:, 1], log_e], dim=-1))
        hr_o = self.hr_head(hr_in)
        mu_hr = 75.0 + 15.0 * hr_o[:, 0]
        b_hr = F.softplus(hr_o[:, 1]) + 0.3

        return {"rr_mu": mu_rr, "rr_b": b_rr, "hr_mu": mu_hr, "hr_b": b_hr}

    def forward(self, disp):
        return self._forward_single(disp)

    def predict_uncertainty(self, disp, n_samples=20):
        self.train()
        preds = {"rr_mu": [], "rr_b": [], "hr_mu": [], "hr_b": []}
        with torch.no_grad():
            for _ in range(n_samples):
                o = self._forward_single(disp)
                for k in preds:
                    preds[k].append(o[k])
        for k in preds:
            preds[k] = torch.stack(preds[k], dim=0)

        results = {}
        for vital in ["rr", "hr"]:
            mu_m = preds[f"{vital}_mu"]
            b_m = preds[f"{vital}_b"]
            mean_pred = mu_m.mean(dim=0)
            var_epi = mu_m.var(dim=0, unbiased=True)
            var_ale = (2.0 * b_m.pow(2)).mean(dim=0)
            var_tot = var_epi + var_ale
            results[f"{vital}_pred"] = mean_pred
            results[f"{vital}_std_total"] = torch.sqrt(var_tot)
            results[f"{vital}_std_epistemic"] = torch.sqrt(var_epi)
            results[f"{vital}_std_aleatoric"] = torch.sqrt(var_ale)
        return results


# -------------------------------------------------------------------------------------------------
# 2. Deep Evidential Regression (DER) Model
# -------------------------------------------------------------------------------------------------
class RadarEvidentialNet(nn.Module):
    """Deep Evidential Regression: outputs Normal-Inverse-Gamma params (gamma, nu, alpha, beta)."""
    def __init__(self, k_bins=16, width=64, p_drop=0.1):
        super().__init__()
        self.backbone = RadarBackbone(k_bins, width, p_drop)
        d = 4 * width
        self.drop = nn.Dropout(p_drop)
        # Each head outputs 4 parameters: [gamma_raw, nu_raw, alpha_raw, beta_raw]
        self.rr_head = nn.Sequential(
            nn.Linear(d + 1, d), nn.GELU(), nn.Dropout(p_drop), nn.Linear(d, 4)
        )
        self.hr_head = nn.Sequential(
            nn.Linear(d + 1, d), nn.GELU(), nn.Dropout(p_drop), nn.Linear(d, 4)
        )

    def forward(self, disp):
        pooled, log_e = self.backbone(disp)

        rr_in = self.drop(torch.cat([pooled[:, 0], log_e], dim=-1))
        rr_o = self.rr_head(rr_in)
        gamma_rr = 15.0 + 6.0 * rr_o[:, 0]
        nu_rr = F.softplus(rr_o[:, 1]) + 1e-4
        alpha_rr = F.softplus(rr_o[:, 2]) + 1.0 + 1e-4  # alpha > 1
        beta_rr = F.softplus(rr_o[:, 3]) + 1e-4

        hr_in = self.drop(torch.cat([pooled[:, 1], log_e], dim=-1))
        hr_o = self.hr_head(hr_in)
        gamma_hr = 75.0 + 15.0 * hr_o[:, 0]
        nu_hr = F.softplus(hr_o[:, 1]) + 1e-4
        alpha_hr = F.softplus(hr_o[:, 2]) + 1.0 + 1e-4  # alpha > 1
        beta_hr = F.softplus(hr_o[:, 3]) + 1e-4

        return {
            "rr_gamma": gamma_rr, "rr_nu": nu_rr, "rr_alpha": alpha_rr, "rr_beta": beta_rr,
            "hr_gamma": gamma_hr, "hr_nu": nu_hr, "hr_alpha": alpha_hr, "hr_beta": beta_hr
        }

    def predict_uncertainty(self, disp, n_samples=None):
        self.eval()
        with torch.no_grad():
            out = self.forward(disp)
        results = {}
        for vital in ["rr", "hr"]:
            gamma = out[f"{vital}_gamma"]
            nu = out[f"{vital}_nu"]
            alpha = out[f"{vital}_alpha"]
            beta = out[f"{vital}_beta"]

            # Mathematical Evidential UQ Decomposition:
            # Aleatoric Variance = beta / (alpha - 1)
            var_ale = beta / (alpha - 1.0 + 1e-6)
            # Epistemic Variance = beta / (nu * (alpha - 1))
            var_epi = beta / (nu * (alpha - 1.0) + 1e-6)
            var_tot = var_ale + var_epi

            results[f"{vital}_pred"] = gamma
            results[f"{vital}_std_total"] = torch.sqrt(var_tot)
            results[f"{vital}_std_epistemic"] = torch.sqrt(var_epi)
            results[f"{vital}_std_aleatoric"] = torch.sqrt(var_ale)
        return results


def evidential_der_loss(y, gamma, nu, alpha, beta, lam=0.01):
    """Deep Evidential Regression Loss (NLL of Student-t + Error Regularization)."""
    mask = torch.isfinite(y)
    if not mask.any():
        return torch.tensor(0.0, device=gamma.device, requires_grad=True)
    y_m, gamma_m = y[mask], gamma[mask]
    nu_m, alpha_m, beta_m = nu[mask], alpha[mask], beta[mask]

    # Student-t NLL
    omega = 2.0 * beta_m * (1.0 + nu_m)
    diff = (y_m - gamma_m).pow(2)
    nll = 0.5 * torch.log(math.pi / nu_m) - alpha_m * torch.log(omega) + \
          (alpha_m + 0.5) * torch.log(diff * nu_m + omega) + \
          torch.lgamma(alpha_m) - torch.lgamma(alpha_m + 0.5)

    # Evidence regularizer penalizing confident errors
    reg = torch.abs(y_m - gamma_m) * (2.0 * nu_m + alpha_m)
    return (nll + lam * reg).mean()


# -------------------------------------------------------------------------------------------------
# 3. Deep Ensemble Model
# -------------------------------------------------------------------------------------------------
class RadarEnsembleNet(nn.Module):
    """Deep Ensemble of M independently initialized RadarUncertaintyNet models."""
    def __init__(self, n_models=3, k_bins=16, width=64, p_drop=0.1):
        super().__init__()
        self.models = nn.ModuleList([
            RadarUncertaintyNet(k_bins=k_bins, width=width, p_drop=p_drop)
            for _ in range(n_models)
        ])

    def forward(self, disp):
        # Returns mean outputs across ensemble
        outs = [m(disp) for m in self.models]
        res = {}
        for k in outs[0]:
            res[k] = torch.stack([o[k] for o in outs], dim=0).mean(dim=0)
        return res

    def predict_uncertainty(self, disp, n_samples=None):
        self.eval()
        outs = []
        with torch.no_grad():
            for m in self.models:
                m.eval()
                outs.append(m(disp))

        results = {}
        for vital in ["rr", "hr"]:
            mu_stack = torch.stack([o[f"{vital}_mu"] for o in outs], dim=0)   # (M, B)
            b_stack = torch.stack([o[f"{vital}_b"] for o in outs], dim=0)     # (M, B)

            mean_pred = mu_stack.mean(dim=0)
            var_epi = mu_stack.var(dim=0, unbiased=True)
            var_ale = (2.0 * b_stack.pow(2)).mean(dim=0)
            var_tot = var_epi + var_ale

            results[f"{vital}_pred"] = mean_pred
            results[f"{vital}_std_total"] = torch.sqrt(var_tot)
            results[f"{vital}_std_epistemic"] = torch.sqrt(var_epi)
            results[f"{vital}_std_aleatoric"] = torch.sqrt(var_ale)
        return results


# -------------------------------------------------------------------------------------------------
# 4. Split Conformal Prediction Calibrator
# -------------------------------------------------------------------------------------------------
class ConformalCalibrator:
    """Split Conformal Prediction for guaranteed distribution-free coverage."""
    def __init__(self, alpha=0.05):
        self.alpha = alpha
        self.q_hat = {"rr": 1.96, "hr": 1.96}

    def calibrate(self, val_y_dict, val_pred_dict):
        """Computes nonconformity quantile q_hat on held-out validation data."""
        for vital in ["rr", "hr"]:
            y = val_y_dict[vital]
            pred = val_pred_dict[f"{vital}_pred"]
            std = val_pred_dict[f"{vital}_std_total"]
            mask = np.isfinite(y) & (std > 1e-6)
            if mask.sum() < 5:
                continue
            scores = np.abs(y[mask] - pred[mask]) / std[mask]
            n = len(scores)
            p = min(1.0, math.ceil((n + 1) * (1.0 - self.alpha)) / n)
            self.q_hat[vital] = float(np.quantile(scores, p))

    def predict_interval(self, pred, std, vital="hr"):
        q = self.q_hat.get(vital, 1.96)
        lower = pred - q * std
        upper = pred + q * std
        return lower, upper, q
