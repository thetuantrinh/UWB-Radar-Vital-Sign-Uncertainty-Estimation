"""Per-person cardiac signal strength, and processing that could recover HR where the signal is weak.

Signal strength (per window, then per person):
  amp_rr   breathing displacement amplitude (mm, RMS in 0.15-0.6 Hz, best bin)
  amp_hr   cardiac-band displacement (mm, RMS in 0.7-3 Hz after removing breathing harmonics)
  ratio    amp_rr / amp_hr (cardiac motion is ~10x smaller than breathing in the literature)
  rank     label-based: rank of the spectral power at the true HR among the HR-band frequencies
           (0 = strongest peak, 0.5 = chance). rank > 0.2 = weak/absent cardiac signal.
Processing ladder (each adds one step), scored by MAE, % <=5 bpm and rank:
  p0 chest bin periodogram          p1 best-SNR bin (= hr_fft_snr)
  p2 PCA of the 16 bins (HR band)   p3 + breathing harmonics regressed out (sin/cos at k*f_rr) before PCA
  p4 + Welch (20 s segments, 75% overlap)   p5 + velocity weighting (x f, counters the low-HR bias)
  p6 + harmonic sum S(f) + 0.5 S(2f)        fused: p-best spectra of the 3 radars averaged
  +calib: peak within +-6 bpm of one labelled window of another recording of the person (see hr_person_methods.py)
Output results/hr_weak_signal.txt.   CPU (classical DSP).
"""
import numpy as np
import torch

from radarnoise.estimators import HR_BAND, RR_BAND, band_peak, bp_weight, harmonic_mask, spectrum

torch.set_num_threads(1)
FS, RADARS, PAD = 20.0, ["novelda", "umain", "fmcw"], 8


def bandpass(x, lo, hi):
    X = torch.fft.rfft(x - x.mean(-1, keepdim=True), dim=-1)
    f = torch.fft.rfftfreq(x.shape[-1], 1 / FS)
    return torch.fft.irfft(X * ((f >= lo) & (f <= hi)), n=x.shape[-1], dim=-1)


def remove_breathing(x, f_rr, kmax=12):
    """x (B, K, L); f_rr (B,) Hz. Least-squares fit of sin/cos at k*f_rr (k=1..kmax) per bin, subtracted."""
    B, K, L = x.shape
    t = torch.arange(L) / FS
    ph = 2 * np.pi * f_rr[:, None, None] * torch.arange(1, kmax + 1)[None, None, :] * t[None, :, None]  # (B, L, k)
    A = torch.cat([torch.sin(ph), torch.cos(ph), torch.ones(B, L, 1), t[None, :, None].expand(B, L, 1)], -1)
    xc = x.transpose(1, 2)                                                                   # (B, L, K)
    coef = torch.linalg.pinv(A) @ xc
    return (xc - A @ coef).transpose(1, 2)


def pca1(x):
    """x (B, K, L) -> first principal component (B, L) across the K bins."""
    x = x - x.mean(-1, keepdim=True)
    C = x @ x.transpose(1, 2)
    w = torch.linalg.eigh(C)[1][..., -1]                                                     # (B, K)
    return (w[:, :, None] * x).sum(1)


def welch(x, seg=400, hop=100):
    L = x.shape[-1]
    w = torch.hann_window(seg, periodic=False)
    S = 0
    n = 0
    for s in range(0, L - seg + 1, hop):
        c = x[..., s:s + seg]
        S = S + torch.fft.rfft((c - c.mean(-1, keepdim=True)) * w, n=L * PAD, dim=-1).abs() ** 2
        n += 1
    return (S / n).sqrt()


def per_window(disp):
    B, K, L = disp.shape
    ar = torch.arange(B)
    S0, f = spectrum(disp, FS, PAD)
    m = (f >= HR_BAND[0]) & (f <= HR_BAND[1])
    fb = f[m]
    rr_pk, rr_snr = band_peak(S0 * bp_weight(f, *RR_BAND), f, *RR_BAND)
    kb = rr_snr.argmax(-1)
    f_rr = rr_pk[ar, kb]
    hm = harmonic_mask(f, *HR_BAND, f_rr)                                                    # (B, F)
    W = bp_weight(f, *HR_BAND)[m]

    def norm(S):
        return S / (S.pow(2).mean(-1, keepdim=True).sqrt() + 1e-12)

    out = {}
    Sh = S0[..., m] * W
    out["p0"] = norm(Sh[ar, disp.new_zeros(B, dtype=torch.long) + CHEST_K] * hm)
    snr = (Sh * hm[:, None]).max(-1).values / ((Sh * hm[:, None]).mean(-1) + 1e-12)
    out["p1"] = norm(Sh[ar, snr.argmax(-1)] * hm)
    xh = bandpass(disp, *HR_BAND)
    S2 = spectrum(pca1(xh), FS, PAD)[0][..., m] * W
    out["p2"] = norm(S2 * hm)
    clean = bandpass(remove_breathing(disp, f_rr), *HR_BAND)
    pc = pca1(clean)
    out["p3"] = norm(spectrum(pc, FS, PAD)[0][..., m] * W)
    S4 = welch(pc)[..., m] * W
    out["p4"] = norm(S4)
    out["p5"] = norm(S4 * fb)
    S6 = out["p5"].clone()
    i2 = torch.searchsorted(f, 2 * fb).clamp(max=len(f) - 1)
    S6 = S6 + 0.5 * norm((welch(pc) * f)[..., i2] * W)
    out["p6"] = norm(S6)
    # strength (mm)
    xr = bandpass(disp[ar, kb], *RR_BAND)
    amp_rr = xr.pow(2).mean(-1).sqrt()
    amp_hr = clean[ar, kb].pow(2).mean(-1).sqrt()
    return out, fb, amp_rr, amp_hr


def rank_of(S, fb, y):
    i = (fb[None] - (torch.as_tensor(y) / 60)[:, None]).abs().argmin(-1)
    p = S.gather(-1, i[:, None])
    return (S >= p).float().mean(-1).numpy()


def peak(S, fb, centre=None, half=6.0):
    S = torch.as_tensor(S)
    if centre is not None:
        S = S * ((60 * fb[None] - torch.as_tensor(centre)[:, None]).abs() <= half)
    return (60 * band_peak(S, fb, fb[0], fb[-1])[0]).numpy()


CHEST_K = None


def main():
    global CHEST_K
    meta = np.load("data/novelda_w40_s2.npz", allow_pickle=True)
    y, subj, rec, best = meta["hr"], meta["subject"], meta["rec"], meta["best_case"]
    spec, amp = {}, {}
    for r in RADARS:
        D = np.load(f"data/{r}_w40_s2.npz", allow_pickle=True)
        assert (D["key"] == meta["key"]).all()
        acc = {}
        for s in range(0, len(y), 128):
            ck = torch.as_tensor(D["chest_k"][s:s + 128].astype(np.int64))
            CHEST_K = ck
            o, fb, a_rr, a_hr = per_window(torch.as_tensor(D["disp"][s:s + 128].astype(np.float32)))
            for k, v in o.items():
                acc.setdefault(k, []).append(v)
            acc.setdefault("amp_rr", []).append(a_rr); acc.setdefault("amp_hr", []).append(a_hr)
        for k, v in acc.items():
            (amp if k.startswith("amp") else spec)[(r, k)] = torch.cat(v)
        print(r, "done", flush=True)
    steps = ["p0", "p1", "p2", "p3", "p4", "p5", "p6"]
    for p in steps:
        spec[("fused", p)] = sum(spec[(r, p)] for r in RADARS) / 3
    np.savez_compressed("results/hr_p6_spectra.npz", fb=fb.numpy(), **{r: spec[(r, "p6")].numpy().astype(np.float16)
                        for r in RADARS + ["fused"]})
    # calibration value (same draw as hr_person_methods.py)
    rng = np.random.RandomState(0)
    calib = np.full(len(y), np.nan, np.float32)
    for s in np.unique(subj):
        recs = np.unique(rec[subj == s])
        first = {q: np.flatnonzero(rec == q)[0] for q in recs}
        for q in recs:
            calib[rec == q] = y[first[rng.choice([o for o in recs if o != q])]]

    subjects = sorted(np.unique(subj), key=lambda s: np.nanmean(y[subj == s]))
    L = []
    for cond, sel in [("all conditions", np.ones(len(y), bool)), ("best case (0.5 m, facing, still)", best)]:
        L.append(f"\n=== {cond}: {sel.sum()} windows ===")
        L.append("-- per person signal strength (Novelda best bin; median over windows) and true-HR rank per radar (p1 -> p6)")
        L.append(f"{'subject':10s} {'HR':>5s} {'amp_rr':>7s} {'amp_hr':>7s} {'ratio':>6s}  " +
                 "  ".join(f"{r[:4]+' p1>p6':>12s}" for r in RADARS) + f"  {'fused p6':>8s}  verdict")
        for s in subjects:
            j = sel & (subj == s)
            a_rr = np.median(amp[("novelda", "amp_rr")].numpy()[j]); a_hr = np.median(amp[("novelda", "amp_hr")].numpy()[j])
            rk = {}
            for r in RADARS + ["fused"]:
                for p in ["p1", "p6"]:
                    rk[(r, p)] = np.nanmean(rank_of(spec[(r, p)][j], fb, y[j]))
            bestrank = min(rk[(r, "p6")] for r in RADARS + ["fused"])
            verdict = "strong" if bestrank < 0.1 else "moderate" if bestrank < 0.2 else "WEAK"
            L.append(f"{s:10s} {np.nanmean(y[j]):5.1f} {a_rr:7.3f} {a_hr:7.3f} {a_rr / a_hr:6.1f}  " +
                     "  ".join(f"{rk[(r, 'p1')]:5.2f}>{rk[(r, 'p6')]:5.2f}  " for r in RADARS) +
                     f"  {rk[('fused', 'p6')]:8.2f}  {verdict}")
        L.append("-- processing ladder: MAE / % <=5 / mean rank (pooled), then per-person MAE")
        L.append(f"{'method':22s} {'MAE':>5s} {'<=5':>4s} {'rank':>5s} {'subjMed':>7s}  " + " ".join(f"{s[:7]:>7s}" for s in subjects))
        rows = [(f"{r} {p}", spec[(r, p)], None) for r in RADARS + ["fused"] for p in steps]
        rows += [(f"{r} p6 +calib", spec[(r, "p6")], calib) for r in RADARS + ["fused"]]
        rows += [(f"{r} p1 +calib", spec[(r, "p1")], calib) for r in ["novelda", "fused"]]
        for name, S, c in rows:
            pr = peak(S[sel], fb, None if c is None else c[sel])
            e = np.abs(pr - y[sel])
            rk = np.nanmean(rank_of(S[sel], fb, y[sel]))
            ps = [np.nanmean(e[subj[sel] == s]) for s in subjects]
            L.append(f"{name:22s} {np.nanmean(e):5.2f} {100 * np.nanmean(e <= 5):4.0f} {rk:5.2f} {np.nanmedian(ps):7.2f}  " +
                     " ".join(f"{v:7.1f}" for v in ps))
        e = np.abs(calib[sel] - y[sel])
        L.append(f"{'calib alone':22s} {np.nanmean(e):5.2f} {100 * np.nanmean(e <= 5):4.0f} {'':5s} {'':7s}  " +
                 " ".join(f"{np.nanmean(e[subj[sel] == s]):7.1f}" for s in subjects))
    txt = "\n".join(L)
    print(txt)
    open("results/hr_weak_signal.txt", "w").write(__doc__ + txt + "\n")


if __name__ == "__main__":
    main()
