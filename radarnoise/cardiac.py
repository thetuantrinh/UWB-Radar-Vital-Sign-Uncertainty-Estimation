"""Best heart-rate processing, torch on CPU or CUDA.

Chains on displacement windows (B, 16 range bins, L samples at 20 Hz), on the HR grid 0.6-3.0 Hz (769 bins):
  p1   best-SNR bin periodogram, breathing harmonics masked (= estimators.hr_fft_snr, on this grid)
  p3   breathing waveform (sin/cos at k*f_RR, k=1..12, + linear trend) regressed out of every bin, PCA over bins
  p4   p3 + Welch spectrum (20 s segments, 75 % overlap)
  p4h  p4 + harmonic sum S(f) + 0.5 S(2f)                       <- best for slow hearts (< 60 bpm)
  p6   p4 x f (velocity weighting) + harmonic sum               <- best for normal / fast hearts
  p6L  p6 with a gentler low edge (0.55 Hz, order 2)
Decoding: peak_q -> (HR bpm, prominence = peak / highest other local maximum > 6 bpm away). Recording level =
spectra averaged over the recording's windows. Rules:
  fixed (no labels of the person): fused p6, recording average, prominence < threshold -> normal HR (training mean)
  enrolment (one labelled window of another recording): enrol < 60 -> p4h else p6, peak within +-6 bpm of enrol HR
"""
import numpy as np
import torch

from .estimators import RR_BAND, band_peak, bp_weight, harmonic_mask, spectrum

FS, PAD, GRID = 20.0, 8, (0.6, 3.0)
CHAINS = ["p1", "p3", "p4", "p4h", "p6", "p6L"]


def bandpass(x, lo, hi, fs=FS):
    X = torch.fft.rfft(x - x.mean(-1, keepdim=True), dim=-1)
    f = torch.fft.rfftfreq(x.shape[-1], 1 / fs).to(x.device)
    return torch.fft.irfft(X * ((f >= lo) & (f <= hi)), n=x.shape[-1], dim=-1)


def remove_breathing(x, f_rr, kmax=12, fs=FS):
    """x (B, K, L); f_rr (B,) Hz -> x minus its least-squares fit of sin/cos at k*f_rr (k=1..kmax) + trend."""
    B, K, L = x.shape
    t = torch.arange(L, device=x.device) / fs
    ph = 2 * np.pi * f_rr[:, None, None] * torch.arange(1, kmax + 1, device=x.device)[None, None, :] * t[None, :, None]
    A = torch.cat([torch.sin(ph), torch.cos(ph), torch.ones(B, L, 1, device=x.device),
                   t[None, :, None].expand(B, L, 1)], -1)
    xc = x.transpose(1, 2)
    return (xc - A @ (torch.linalg.pinv(A) @ xc)).transpose(1, 2)


def pca1(x):
    """x (B, K, L) -> first principal component across the K bins (B, L)."""
    x = x - x.mean(-1, keepdim=True)
    w = torch.linalg.eigh(x @ x.transpose(1, 2))[1][..., -1]
    return (w[:, :, None] * x).sum(1)


def welch(x, seg=400, hop=100, L_pad=None):
    L = x.shape[-1]
    w = torch.hann_window(seg, periodic=False, device=x.device)
    S, n = 0, 0
    for s in range(0, L - seg + 1, hop):
        c = x[..., s:s + seg]
        S = S + torch.fft.rfft((c - c.mean(-1, keepdim=True)) * w, n=(L_pad or L) * PAD, dim=-1).abs() ** 2
        n += 1
    return (S / n).sqrt()


def _norm(S):
    return S / (S.pow(2).mean(-1, keepdim=True).sqrt() + 1e-12)


def chains(disp, which=CHAINS):
    """disp (B, 16, L) displacement (mm) -> ({chain: normalised spectrum (B, F)}, grid Hz (F,))."""
    B = disp.shape[0]
    ar = torch.arange(B, device=disp.device)
    S0, f = spectrum(disp, FS, PAD)
    m = (f >= GRID[0]) & (f <= GRID[1])
    fb = f[m]
    rr_pk, rr_snr = band_peak(S0 * bp_weight(f, *RR_BAND), f, *RR_BAND)
    f_rr = rr_pk[ar, rr_snr.argmax(-1)]
    W7, W6 = bp_weight(f, 0.7, 3.0)[m], bp_weight(f, 0.55, 3.0, order=2)[m]
    o = {}
    if "p1" in which:
        Sh = S0[..., m] * W7 * harmonic_mask(f, *GRID, f_rr)[:, None]
        snr = Sh.max(-1).values / (Sh.mean(-1) + 1e-12)
        o["p1"] = _norm(Sh[ar, snr.argmax(-1)])
    pc = pca1(bandpass(remove_breathing(disp, f_rr), 0.55, 3.0))
    if "p3" in which:
        o["p3"] = _norm(spectrum(pc, FS, PAD)[0][..., m] * W7)
    Sw = welch(pc)
    i2 = torch.searchsorted(f, 2 * fb).clamp(max=len(f) - 1)
    p4 = _norm(Sw[..., m] * W7)
    if "p4" in which:
        o["p4"] = p4
    if "p4h" in which:
        o["p4h"] = _norm(p4 + 0.5 * _norm(Sw[..., i2] * W7))
    if "p6" in which:
        o["p6"] = _norm(_norm(Sw[..., m] * W7 * fb) + 0.5 * _norm(Sw[..., i2] * W7 * 2 * fb))
    if "p6L" in which:
        o["p6L"] = _norm(_norm(Sw[..., m] * W6 * fb) + 0.5 * _norm(Sw[..., i2] * W6 * 2 * fb))
    return o, fb


def peak_q(S, fbpm, centre=None, half=6.0):
    """S (N, F) numpy spectra, fbpm (F,) grid in bpm -> (HR bpm, prominence). centre: search only +-half around it."""
    S = np.asarray(S, np.float32)
    if centre is not None:
        S = S * (np.abs(fbpm[None] - np.asarray(centre)[:, None]) <= half)
    i = S.argmax(1)
    hr = fbpm[i]
    loc = np.zeros_like(S, bool)
    loc[:, 1:-1] = (S[:, 1:-1] >= S[:, :-2]) & (S[:, 1:-1] >= S[:, 2:])
    second = np.where(loc & (np.abs(fbpm[None] - hr[:, None]) > 6), S, 0).max(1)
    return hr, S.max(1) / (second + 1e-6)


def rec_mean(S, rec):
    """Average spectra over each recording's windows (same shape as S)."""
    out = np.empty(S.shape, np.float32)
    for q in np.unique(rec):
        i = rec == q
        out[i] = np.asarray(S[i], np.float32).mean(0)
    return out


def fit_gate(hr, q, y, normal):
    """Prominence threshold minimising MAE of where(q >= t, hr, normal) on (training) windows."""
    TH = np.quantile(q, np.linspace(0, 0.99, 100))
    return float(TH[int(np.argmin([np.nanmean(np.abs(np.where(q >= t, hr, normal) - y)) for t in TH]))])


def enrol_values(y, subj, rec, seed=0):
    """Enrolment HR per window: PPG HR of the first window of a random OTHER recording of the same person."""
    rng = np.random.RandomState(seed)
    out = np.full(len(y), np.nan, np.float32)
    for s in np.unique(subj):
        rs = np.unique(rec[subj == s])
        for q in rs:
            o = rng.choice([x for x in rs if x != q])
            out[rec == q] = y[np.flatnonzero(rec == o)[0]]
    return out


def enrol_rule(S_p4h_rec, S_p6_rec, fbpm, enrol, switch=60.0, half=6.0):
    """Enrolment rule: slow-heart chain if enrol < switch, else velocity-weighted chain; peak within +-half of enrol."""
    a = peak_q(S_p4h_rec, fbpm, enrol, half)[0]
    b = peak_q(S_p6_rec, fbpm, enrol, half)[0]
    return np.where(enrol < switch, a, b)
