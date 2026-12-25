"""HR peak-picking network on the best classical chains.

Input per window, on the HR grid 0.6-3.0 Hz (769 bins, 0.19 bpm):
  16 spectra = radar {novelda, umain, fmcw, fused} x chain {p4h, p6} x level {window, recording average}
  + bpm coordinate channel (lets the net learn a population prior when the spectra are weak)
  + optional enrolment channel: Gaussian (sigma 4 bpm) at the HR of one labelled window of ANOTHER recording of the
    same person (--calib prior); omitted for the subject-independent model (--calib none)
Output: one logit per frequency bin; trained with cross-entropy to a Gaussian target (sigma 2 bpm) at the PPG HR;
prediction = local soft-argmax around the arg-max bin. Predicting a position on the spectrum (instead of regressing
a number) avoids the shrinkage to the population mean that the regression models showed.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RADARS4 = ["novelda", "umain", "fmcw", "fused"]
CHAINS2 = ["p4h", "p6"]


def build_inputs(cache, rec):
    """cache: npz from scripts/hr_person_select.py -> (N, 16, F) float16 spectra, bpm grid (F,)."""
    Z = np.load(cache)
    fbpm = (60 * Z["fb"]).astype(np.float32)
    recs = np.unique(rec)
    idx = [np.flatnonzero(rec == q) for q in recs]
    chans = []
    for r in RADARS4:
        for c in CHAINS2:
            S = Z[f"{r}|{c}"].astype(np.float32)
            R = np.empty_like(S)
            for i in idx:
                R[i] = S[i].mean(0)
            for X in (S, R):
                X = X / (X.max(1, keepdims=True) + 1e-6)
                chans.append(X.astype(np.float16))
    return np.stack(chans, 1), fbpm


def eval_calib(y, subj, rec):
    """Enrolment HR exactly as in the DSP analysis (hr_person_methods/rule): first window of a random other recording."""
    rng = np.random.RandomState(0)
    calib = np.full(len(y), np.nan, np.float32)
    for s in np.unique(subj):
        rs = np.unique(rec[subj == s])
        for q in rs:
            o = rng.choice([x for x in rs if x != q])
            calib[rec == q] = y[np.flatnonzero(rec == o)[0]]
    return calib


class CalibSampler:
    """Training-time enrolment: label of a random window from a random OTHER recording of the same person."""

    def __init__(self, y, subj, rec):
        self.y, self.rec = y, rec
        self.pool = {s: np.flatnonzero(subj == s) for s in np.unique(subj)}
        self.subj = subj

    def __call__(self, j, rng):
        out = np.empty(len(j), np.float32)
        for a, i in enumerate(j):
            p = self.pool[self.subj[i]]
            for _ in range(20):
                k = p[rng.randint(len(p))]
                if self.rec[k] != self.rec[i]:
                    break
            out[a] = self.y[k]
        return out


class Block(nn.Module):
    def __init__(self, ch, dil):
        super().__init__()
        self.c1 = nn.Conv1d(ch, ch, 9, padding=4 * dil, dilation=dil)
        self.c2 = nn.Conv1d(ch, ch, 1)
        self.n = nn.GroupNorm(8, ch)

    def forward(self, x):
        return x + self.c2(F.gelu(self.n(self.c1(x))))


class HRSpecNet(nn.Module):
    def __init__(self, in_ch, ch=64, dils=(1, 2, 4, 8, 16, 32, 64, 1)):
        super().__init__()
        self.inp = nn.Conv1d(in_ch, ch, 1)
        self.blocks = nn.Sequential(*[Block(ch, d) for d in dils])
        self.out = nn.Conv1d(ch, 1, 1)

    def forward(self, x):
        return self.out(self.blocks(self.inp(x)))[:, 0]          # (B, F) logits


def make_x(spec, fbpm, calib=None, sigma=4.0):
    """spec (B, 16, F) tensor; calib (B,) bpm or None -> (B, 17 or 18, F)."""
    B, _, Fn = spec.shape
    g = torch.as_tensor(fbpm, device=spec.device)
    coord = ((g - 72.0) / 30.0)[None, None].expand(B, 1, Fn)
    parts = [spec.float(), coord]
    if calib is not None:
        parts.append(torch.exp(-0.5 * ((g[None] - calib[:, None]) / sigma) ** 2)[:, None])
    return torch.cat(parts, 1)


def target(y, fbpm, sigma=2.0):
    g = torch.as_tensor(fbpm, device=y.device)
    t = torch.exp(-0.5 * ((g[None] - y[:, None]) / sigma) ** 2)
    return t / t.sum(1, keepdim=True)


def decode(logits, fbpm, half=8):
    """Local soft-argmax (+-half bins around the arg-max) -> bpm; also the peak probability (confidence)."""
    p = logits.float().softmax(1)
    i = p.argmax(1)
    off = torch.arange(-half, half + 1, device=p.device)
    k = (i[:, None] + off[None]).clamp(0, p.shape[1] - 1)
    w = p.gather(1, k)
    g = torch.as_tensor(fbpm, device=p.device)[k]
    return (w * g).sum(1) / w.sum(1), w.sum(1)
