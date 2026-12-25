"""Where does the first-order leakage model hold? UWB radars, real best-case windows. Draws are made on
the CPU (same on any machine), demodulation and rates on --device.
With z = c + s the chest-bin IQ, t the principal axis of the clean arc and n its normal, the tangential part of the
drift terms of Eq. (11) is  gain: l g Re{mean(z) t*} = l g |c| sin(psi),  phase: phi Re{j mean(z) t*} = phi (a + |c| cos(psi)).
Breathing-band vibration and common-mode body motion of d(t) mm rotate every bin by phi(t) = 4 pi d(t) / lambda, so they
follow the phase form with the phase actually applied.
Both are components of the measured mean IQ value, so the signed model can be evaluated on every real window without
estimating a, c or psi. Predicted leakage relative to breathing:
  signed   kappa l |component of mean(z)| / sqrt(P)      proxy    kappa l |mean(z)| / sqrt(P)  (both used in R1)
           kappa l is the in-band RMS of the drift: R1 values for gain and phase drift, 4 pi l / (lambda sqrt(2)) for the
           sinusoidal vibration; body motion (drift plus random jerks) has no closed form, so these columns are empty
  first    the signed form without the two approximations of its amplitudes: in-band RMS of the drift actually applied
           instead of kappa l, in-band RMS of the clean tangential motion instead of sqrt(P); still first order
  fixed    in-band RMS of the tangential part of drift(t) z(t) for the clean axis t, i.e. without the first-order step
Measured minus "fixed" is the rotation of the estimated axis, which the model does not contain.
Measured leakage: in-band (0.15-0.6 Hz) RMS of the degraded displacement after regressing out the clean waveform, divided
by the RMS of the regressed breathing component. Several independent draws of every level.
    python experiments/leakage.py --radar novelda [--draws 3]      -> results/networks/leakage_<radar>.npz, .csv (levels), _bins.csv
"""
import argparse
import csv
import os

import numpy as np
import torch
from scipy.signal import detrend
from scipy.stats import spearmanr

from common import OUT, ROOT, seed_of
from radarnoise.constants import FS_OUT, RADARS
from radarnoise.demod import demodulate
from radarnoise.estimators import estimate
from radarnoise.noise import NOISES, apply

KINDS = ("gain_drift", "phase_noise", "vibration_rr", "body_motion")
EDGES = [0, 0.03, 0.1, 0.3, 1, 3, np.inf]


def kappa(kind, lam):
    """In-band RMS of the drift (relative gain or rad) per unit level; lam in m, motion levels in mm."""
    return {"gain_drift": 0.72, "phase_noise": 0.50, "vibration_rr": 4 * np.pi / (lam * 1e3) / np.sqrt(2)}.get(kind, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--radar", required=True, choices=["novelda", "umain"])
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.12)                     # never crowds out a training job
    Z = np.load(os.path.join(ROOT, "data", f"{a.radar}_w40_s2_best.npz"), allow_pickle=True)
    z, y = torch.as_tensor(Z["iq"]), Z["rr"].astype(float)
    k0, L, B = torch.as_tensor(Z["chest_k"].astype(np.int64)), np.isfinite(y), torch.arange(len(z))
    ctx = dict(k0=k0, lam=RADARS[a.radar]["wavelength_m"], fs=FS_OUT)
    f = np.fft.rfftfreq(z.shape[-1], 1 / FS_OUT)
    band = (f >= 0.15) & (f <= 0.6)

    def inband(d):
        X = np.fft.rfft(d - d.mean(-1, keepdims=True), axis=-1)
        X[:, ~band] = 0
        return np.fft.irfft(X, d.shape[-1], axis=-1)

    c = z[B, k0].numpy().astype(np.complex128)
    m = c.mean(-1)
    u = c - m[:, None]
    P = (np.abs(u) ** 2).mean(-1)
    t = np.exp(0.5j * np.angle((u ** 2).mean(-1)))                            # principal axis of a complex trajectory
    tang0 = inband((u * t.conj()[:, None]).real)
    size = np.sqrt((tang0 ** 2).mean(-1))
    comp = {k: np.abs(((m if k == "gain_drift" else 1j * m) * t.conj()).real) for k in KINDS}

    def run(x):
        d, e = [], []
        for s in range(0, len(x), 64):                                       # small batches: may share the GPU with training
            k = k0[s:s + 64]
            D = torch.nan_to_num(demodulate(a.radar, x[s:s + 64].to(a.device)).float(), 0.0)
            e.append(estimate(D, FS_OUT, k.to(a.device))["rr_fft_snr"].cpu().numpy())
            d.append(D.cpu()[B[:len(k)], k].numpy().astype(float))
        return inband(np.concatenate(d)), np.abs(np.concatenate(e) - y)

    d0, e0 = run(z)
    rows, keep = [], {}
    for kind in KINDS:
        kap = kappa(kind, ctx["lam"])
        for lv in NOISES[kind]["levels"]:
            meas, err, first, fixed = [], [], [], []
            for r in range(a.draws):
                g = torch.Generator().manual_seed(seed_of("leak", kind, lv, r))
                x = apply(kind, z, lv, g, ctx)
                m1 = x[B, k0].numpy().astype(np.complex128) / c
                drift = m1.real - 1 if kind == "gain_drift" else np.unwrap(np.angle(m1), axis=-1)
                first.append(comp[kind] * np.sqrt((inband(detrend(drift)) ** 2).mean(-1)) / size)
                w = inband(detrend(((m1 - 1) * c * t.conj()[:, None]).real))
                w -= ((w * tang0).sum(-1) / (tang0 ** 2).sum(-1))[:, None] * tang0
                fixed.append(np.sqrt((w ** 2).mean(-1)) / size)
                d, e = run(x)
                b = (d * d0).sum(-1) / (d0 * d0).sum(-1)
                res = np.sqrt(((d - b[:, None] * d0) ** 2).mean(-1))
                meas.append(res / (np.abs(b) * np.sqrt((d0 ** 2).mean(-1)) + 1e-12))
                err.append(e)
            meas, err, first, fixed = map(np.array, (meas, err, first, fixed))
            sig, prox = kap * lv * comp[kind] / np.sqrt(P), kap * lv * np.abs(m) / np.sqrt(P)
            keep.update({f"{kind}|{lv}|meas": meas, f"{kind}|{lv}|err": err, f"{kind}|{lv}|signed": sig,
                         f"{kind}|{lv}|proxy": prox, f"{kind}|{lv}|first": first, f"{kind}|{lv}|fixed": fixed})
            q = lambda p: np.percentile(meas / p, [50, 25, 75])
            s, x, o, h = q(sig), q(prox), q(first), q(fixed)
            rows.append(dict(radar=a.radar, degradation=kind, level=lv, draws=a.draws, windows=len(z),
                             predicted_signed=np.median(sig), measured=np.median(meas), ratio_signed=s[0],
                             ratio_signed_q25=s[1], ratio_signed_q75=s[2], ratio_proxy=x[0], ratio_proxy_q25=x[1],
                             ratio_proxy_q75=x[2], ratio_first=o[0], ratio_first_q25=o[1],
                             ratio_first_q75=o[2], ratio_fixed=h[0], ratio_fixed_q25=h[1], ratio_fixed_q75=h[2],
                             predicted_first=np.median(first), rho_first=np.mean([spearmanr(i, k)[0] for i, k in zip(first, meas)]),
                             rho_signed=np.mean([spearmanr(sig, i)[0] for i in meas]),
                             rho_proxy=np.mean([spearmanr(prox, i)[0] for i in meas]),
                             share_above_1=(meas > 1).mean(), mae_clean=e0[L].mean(), mae=err[:, L].mean()))
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
    bins = []
    for kind in KINDS:
        lev = NOISES[kind]["levels"]
        cat = lambda n: np.concatenate([np.broadcast_to(keep[f"{kind}|{lv}|{n}"], (a.draws, len(z))).ravel() for lv in lev])
        sig, meas, err = cat("first"), cat("meas"), cat("err")
        base, lab = np.tile(e0, a.draws * len(lev)), np.tile(L, a.draws * len(lev))
        for lo, hi in zip(EDGES[:-1], EDGES[1:]):
            k = (sig >= lo) & (sig < hi)
            if k.sum() < 50:
                continue
            r = np.percentile(meas[k] / sig[k], [50, 25, 75])
            bins.append(dict(radar=a.radar, degradation=kind, eta_low=lo, eta_high=hi, n=int(k.sum()), ratio=r[0], q25=r[1],
                             q75=r[2], within_factor_2=((meas[k] / sig[k] > 0.5) & (meas[k] / sig[k] < 2)).mean(),
                             measured=np.median(meas[k]), error_increase=(err - base)[k & lab].mean(),
                             share_error_above_2=(err[k & lab] > 2).mean()))
            print({n: round(v, 3) if isinstance(v, float) else v for n, v in bins[-1].items()}, flush=True)
    for R, name in ((rows, ""), (bins, "_bins")):
        with open(os.path.join(OUT, f"leakage_{a.radar}{name}.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(R[0]))
            w.writeheader()
            w.writerows([{k: ("" if np.isnan(v) else f"{v:.6g}") if isinstance(v, float) else v for k, v in r.items()}
                         for r in R])
    np.savez_compressed(os.path.join(OUT, f"leakage_{a.radar}.npz"), window=np.arange(len(z)), rr=y, clean_error=e0, **keep)


if __name__ == "__main__":
    main()
