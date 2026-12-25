"""Per-person choice of HR processing. Every person has a different cardiac signal strength (hr_weak_signal.py), so
the best radar / processing chain can differ per person. Candidate methods = radar {novelda, umain, fmcw, fused}
x chain {p1, p3, p4, p4h, p6, p6L} x level {window, rec} x {raw, gated (weak -> normal HR), +calib (+-6 bpm)}:
  p1  best-SNR bin periodogram (= hr_fft_snr)        p3  breathing harmonics regressed out + PCA over bins
  p4  p3 + Welch (20 s, 75 % overlap)                p4h p4 + harmonic sum S(f) + 0.5 S(2f)
  p6  p4 x f (velocity) + harmonic sum               p6L p6 with a gentler low edge (0.55 Hz, order 2) for HR < 50
  window = 40 s window spectrum, rec = averaged over the recording
  gated  = peak prominence below a threshold (tuned on the fold's training subjects) -> training-mean HR
  +calib = peak searched within +-6 bpm of one labelled window of another recording of the person
Selection strategies (person = a test subject):
  global     one method for everybody: best on the fold's training subjects (no calib candidates)
  label-free per person, among raw methods: the most stable within recordings (median |window - recording median|),
             then its gated version; no labels of the person
  enrolment  per person and recording: best candidate on ONE other labelled recording of the same person
             (rotating; the scored recording is never used to choose)
  oracle     per person best candidate on all of the person's labels (upper bound, NOT a valid result)
Output results/hr_person_select.txt, results/hr_person_select.npz, results/figs/hr_person_heatmap.png.  CPU.
"""
import os

import numpy as np
import torch

from radarnoise.data import split
from radarnoise.estimators import RR_BAND, band_peak, bp_weight, harmonic_mask, spectrum
from scripts.hr_weak_signal import bandpass, pca1, remove_breathing, welch

torch.set_num_threads(1)
FS, PAD, GRID = 20.0, 8, (0.6, 3.0)
RADARS = ["novelda", "umain", "fmcw"]
CHAINS = ["p1", "p3", "p4", "p4h", "p6", "p6L"]
CACHE = "results/hr_variant_spectra.npz"


def norm(S):
    return S / (S.pow(2).mean(-1, keepdim=True).sqrt() + 1e-12)


def variants(disp):
    B, K, L = disp.shape
    ar = torch.arange(B)
    S0, f = spectrum(disp, FS, PAD)
    m = (f >= GRID[0]) & (f <= GRID[1])
    fb = f[m]
    rr_pk, rr_snr = band_peak(S0 * bp_weight(f, *RR_BAND), f, *RR_BAND)
    f_rr = rr_pk[ar, rr_snr.argmax(-1)]
    hm = harmonic_mask(f, *GRID, f_rr)
    W7, W6 = bp_weight(f, 0.7, 3.0)[m], bp_weight(f, 0.55, 3.0, order=2)[m]
    Sh = S0[..., m] * W7 * hm[:, None]
    snr = Sh.max(-1).values / (Sh.mean(-1) + 1e-12)
    o = {"p1": norm(Sh[ar, snr.argmax(-1)])}
    pc = pca1(bandpass(remove_breathing(disp, f_rr), 0.55, 3.0))
    o["p3"] = norm(spectrum(pc, FS, PAD)[0][..., m] * W7)
    Sw = welch(pc)
    i2 = torch.searchsorted(f, 2 * fb).clamp(max=len(f) - 1)
    o["p4"] = norm(Sw[..., m] * W7)
    o["p4h"] = norm(o["p4"] + 0.5 * norm(Sw[..., i2] * W7))
    o["p6"] = norm(norm(Sw[..., m] * W7 * fb) + 0.5 * norm(Sw[..., i2] * W7 * 2 * fb))
    o["p6L"] = norm(norm(Sw[..., m] * W6 * fb) + 0.5 * norm(Sw[..., i2] * W6 * 2 * fb))
    return o, fb


def build_cache(meta):
    spec = {}
    for r in RADARS:
        D = np.load(f"data/{r}_w40_s2.npz", allow_pickle=True)
        assert (D["key"] == meta["key"]).all()
        acc = {}
        for s in range(0, len(D["hr"]), 128):
            o, fb = variants(torch.as_tensor(D["disp"][s:s + 128].astype(np.float32)))
            for k, v in o.items():
                acc.setdefault(k, []).append(v.numpy().astype(np.float16))
        for k, v in acc.items():
            spec[f"{r}|{k}"] = np.concatenate(v)
        print(r, "spectra done", flush=True)
    for c in CHAINS:
        spec[f"fused|{c}"] = (sum(spec[f"{r}|{c}"].astype(np.float32) for r in RADARS) / 3).astype(np.float16)
    np.savez(CACHE, fb=fb.numpy(), **spec)


def peak_q(S, fbpm, centre=None, half=6.0):
    S = S.astype(np.float32)
    if centre is not None:
        S = S * (np.abs(fbpm[None] - centre[:, None]) <= half)
    i = S.argmax(1)
    hr = fbpm[i]
    loc = np.zeros_like(S, bool)
    loc[:, 1:-1] = (S[:, 1:-1] >= S[:, :-2]) & (S[:, 1:-1] >= S[:, 2:])
    second = np.where(loc & (np.abs(fbpm[None] - hr[:, None]) > 6), S, 0).max(1)
    return hr, S.max(1) / (second + 1e-6)


def main():
    meta = np.load("data/novelda_w40_s2.npz", allow_pickle=True)
    y, subj, rec, best, fold = meta["hr"], meta["subject"], meta["rec"], meta["best_case"], meta["fold"]
    if not os.path.exists(CACHE):
        build_cache(meta)
    Z = np.load(CACHE)
    fbpm = 60 * Z["fb"]
    W = {k: meta[k] for k in ["hr", "subject", "fold", "best_case"]}
    folds = sorted(set(fold.tolist()))
    trn = {f: np.concatenate(split(W, f)[:2]) for f in folds}
    const = np.zeros(len(y), np.float32)
    for f in folds:
        const[fold == f] = np.nanmean(y[trn[f]])
    recs = np.unique(rec)
    rec_idx = {q: np.flatnonzero(rec == q) for q in recs}
    # calibration (same draw as hr_person_methods.py / hr_weak_signal.py) and the enrolment recording of each recording
    rng = np.random.RandomState(0)
    calib = np.full(len(y), np.nan, np.float32)
    enrol_of = {}
    for s in np.unique(subj):
        rs = np.unique(rec[subj == s])
        for q in rs:
            o = rng.choice([x for x in rs if x != q])
            calib[rec == q] = y[rec_idx[o][0]]
            enrol_of[q] = o

    names, preds, kinds = [], [], []
    for r in RADARS + ["fused"]:
        for c in CHAINS:
            S = Z[f"{r}|{c}"]
            for lvl in ["window", "rec"]:
                if lvl == "rec":
                    S2 = np.empty(S.shape, np.float32)
                    for q in recs:
                        S2[rec_idx[q]] = S[rec_idx[q]].astype(np.float32).mean(0)
                else:
                    S2 = S
                hr, q = peak_q(S2, fbpm)
                g = np.empty(len(y), np.float32)
                for f in folds:
                    tr, te = trn[f], fold == f
                    TH = np.quantile(q[tr], np.linspace(0, 0.99, 100))
                    errs = [np.nanmean(np.abs(np.where(q[tr] >= t, hr[tr], const[tr]) - y[tr])) for t in TH]
                    t = TH[int(np.argmin(errs))]
                    g[te] = np.where(q[te] >= t, hr[te], const[te])
                hc = peak_q(S2, fbpm, calib)[0]
                base = f"{r} {c} {lvl}"
                names += [base, base + " gated", base + " +calib"]
                preds += [hr, g, hc]
                kinds += ["raw", "gated", "calib"]
        print(r, "methods done", flush=True)
    names += ["normal HR (constant)", "calib alone"]
    preds += [const, calib]
    kinds += ["gated", "calib"]
    P = np.stack(preds).astype(np.float32)                    # (M, N)
    E = np.abs(P - y[None])
    kinds = np.array(kinds)
    nocal = np.flatnonzero(kinds != "calib")

    out = {}
    # global: best non-calib method on training subjects
    out["global"] = np.empty(len(y), np.float32); glob_name = {}
    for f in folds:
        mi = nocal[np.argmin(np.nanmean(E[nocal][:, trn[f]], 1))]
        out["global"][fold == f] = P[mi, fold == f]; glob_name[f] = names[mi]
    subjects = sorted(np.unique(subj), key=lambda s: np.nanmean(y[subj == s]))
    raw = np.flatnonzero(kinds == "raw")
    out["label-free"] = np.empty(len(y), np.float32); lf_name = {}
    for s in subjects:
        j = subj == s
        stab = []
        for mi in raw:
            dev = [np.median(np.abs(P[mi, rec_idx[q]] - np.median(P[mi, rec_idx[q]]))) for q in np.unique(rec[j])]
            stab.append(np.median(dev))
        mi = raw[int(np.argmin(stab))] + 1                     # its gated version
        out["label-free"][j] = P[mi, j]; lf_name[s] = names[mi]
    for tag, pool in [("enrolment (no calib)", nocal), ("enrolment (+calib)", np.arange(len(names)))]:
        out[tag] = np.empty(len(y), np.float32); cnt = {}
        for q in recs:
            o = rec_idx[enrol_of[q]]
            mi = pool[int(np.argmin(np.nanmean(E[pool][:, o], 1)))]
            out[tag][rec_idx[q]] = P[mi, rec_idx[q]]
            cnt.setdefault(subj[rec_idx[q][0]], []).append(names[mi])
        if tag == "enrolment (+calib)":
            en_name = {s: max(set(v), key=v.count) for s, v in cnt.items()}
    out["oracle"] = np.empty(len(y), np.float32); or_name = {}
    for s in subjects:
        j = subj == s
        mi = int(np.argmin(np.nanmean(E[:, j], 1)))
        out["oracle"][j] = P[mi, j]; or_name[s] = names[mi]
    out["normal HR (constant)"] = const
    out["fixed: fused p6 rec gated"] = P[names.index("fused p6 rec gated")]
    out["calib alone"] = calib

    L = [f"global choice per fold: {glob_name}"]
    for cond, sel in [("all conditions", np.ones(len(y), bool)), ("best case (0.5 m, facing, still)", best)]:
        L.append(f"\n=== {cond}: {sel.sum()} windows ===")
        L.append(f"{'strategy':28s} {'MAE':>5s} {'<=5':>4s} {'subjMed':>7s}  " + " ".join(f"{s[:7]:>7s}" for s in subjects))
        for k, p in out.items():
            e = np.abs(p - y)[sel]
            ps = [np.nanmean(e[subj[sel] == s]) for s in subjects]
            L.append(f"{k:28s} {np.nanmean(e):5.2f} {100 * np.nanmean(e <= 5):4.0f} {np.nanmedian(ps):7.2f}  " +
                     " ".join(f"{v:7.1f}" for v in ps))
    L.append("\n=== per person chosen method ===")
    L.append(f"{'subject':10s} {'HR':>5s}  {'oracle (upper bound)':34s} {'enrolment (most often)':34s} label-free")
    for s in subjects:
        L.append(f"{s:10s} {np.nanmean(y[subj == s]):5.1f}  {or_name[s]:34s} {en_name[s]:34s} {lf_name[s]}")
    # family table: best chain per (person, radar) among raw window/rec, no calib  -> heatmap
    fam = [f"{r} {c}" for r in RADARS + ["fused"] for c in CHAINS]
    H = np.zeros((len(subjects), len(fam)))
    for a, s in enumerate(subjects):
        j = subj == s
        for b, fm in enumerate(fam):
            H[a, b] = min(np.nanmean(E[names.index(f"{fm} {l}"), j]) for l in ["window", "rec"])
    L.append("\n=== per person MAE, raw chains (better of window / rec), all conditions ===")
    L.append(f"{'subject':10s} " + " ".join(f"{x:>12s}" for x in fam))
    for a, s in enumerate(subjects):
        L.append(f"{s:10s} " + " ".join(f"{v:12.1f}" for v in H[a]))
    txt = "\n".join(L)
    print(txt)
    open("results/hr_person_select.txt", "w").write(__doc__ + txt + "\n")
    np.savez("results/hr_person_select.npz", H=H, fam=np.array(fam), subjects=np.array(subjects), names=np.array(names),
             **{k.replace(" ", "_"): v for k, v in out.items()})
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(13, 6.5))
    im = ax.imshow(H, cmap="Blues_r", vmin=0, vmax=25, aspect="auto")
    ax.set_xticks(range(len(fam))); ax.set_xticklabels(fam, rotation=70, fontsize=8)
    ax.set_yticks(range(len(subjects)))
    ax.set_yticklabels([f"{s} ({np.nanmean(y[subj == s]):.0f})" for s in subjects], fontsize=8)
    for a in range(H.shape[0]):
        b = int(np.argmin(H[a])); ax.text(b, a, f"{H[a, b]:.1f}", ha="center", va="center", fontsize=7, color="black",
                                          bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    fig.colorbar(im, ax=ax, label="HR MAE (bpm), all conditions")
    ax.set_title("Per-person HR error by radar and processing chain (best per person marked)")
    fig.tight_layout(); os.makedirs("results/figs", exist_ok=True); fig.savefig("results/figs/hr_person_heatmap.png", dpi=130)


if __name__ == "__main__":
    main()
