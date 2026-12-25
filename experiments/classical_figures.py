"""Figures that need no network: rr_curves.pdf (paper, fig:rr) and waveforms.pdf (paper, fig:wave), CPU, about 40 s.
    python experiments/classical_figures.py --out DIR [--only rr_curves waveforms]
Also writes DIR/<name>.json with the plotted numbers. Rewritten on 25 Dec 2026; the original scripts are lost.
rr_curves  MAE of the best-SNR-bin RR estimator from results/survey_<radar>_best.npz (labelled best-case windows).
waveforms  settings inferred from the published curves (checked with check_rebuilt.py):
  respiration  displacement of the chest bin and depth-camera signal, FFT band 0.1 <= f < 0.6 Hz
  heartbeat    breathing harmonics removed from every bin (cardiac.remove_breathing, rate = largest breathing-band peak of the
               chest bin, 8 x zero-padding), 0.7-3 Hz, first principal component over the bins; PPG 0.7-3 Hz. This gives the
               published UMAIN and Novelda curves (r = 1.000) but not the FMCW one (r = 0.94); that setting is still unknown
  |r|          largest |Pearson r| over shifts up to 0.5 s; curves are drawn at that shift, with the sign of r
  box plots    respiration: the 536 windows with an RR label; heartbeat: all 824 best-case windows (all have an HR label);
               null: the same with the reference of a random other participant. Whiskers: 1.5 x interquartile range.
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

from common import RADAR_LIST, ROOT
from figures import COL, GREY, INK                                                        # also sets the rcParams of the paper
from radarnoise.cardiac import pca1, remove_breathing
from radarnoise.estimators import RR_BAND, bp_weight, spectrum

FS, LAG, RESP, CARD = 20, 10, 182, 163                                                    # Hz, samples, example windows
PANEL = [("thermal", "thermal", "SNR dB"), ("phase_noise", "slow-time phase drift", r"rad/$\sqrt{\mathrm{s}}$"),
         ("gain_drift", "gain drift", "relative SD"), ("body_motion", "body motion", "mm"),
         ("vibration_rr", "RR-band vibration", "mm"), ("crop", "short window", "window (s)")]


def rr_curves(out):
    fig, ax = plt.subplots(1, 6, figsize=(7.15, 1.98), sharey=True)
    fig.subplots_adjust(left=.045, right=.995, top=.79, bottom=.25, wspace=.12)
    J = {}
    for r in RADAR_LIST:
        Z = np.load(f"{ROOT}/results/survey_{r}_best.npz", allow_pickle=True)
        E = np.nanmean(np.abs(Z["pred"][:, list(Z["estimators"]).index("rr_fft_snr")] - Z["rr"]), 1)
        cfg = [c.split("|") for c in Z["configs"]]
        const = float(np.nanmean(np.abs(Z["constant"][:, 0] - Z["rr"])))
        for a, (g, title, unit) in zip(ax, PANEL):
            i = [0] + [k for k, c in enumerate(cfg) if c[0] == g]
            a.plot(range(len(i)), E[i], "-o", color=COL[r], lw=1.3, ms=3, mec="w", mew=.6, zorder=3, clip_on=False)
            a.set_xticks(range(len(i)), ["C"] + [f"{float(cfg[k][1]):g}".replace("-", "−") for k in i[1:]], rotation=90)
            a.set_title(title)
            a.set_xlabel(unit)
            J.setdefault(g, {"levels": ["clean"] + [cfg[k][1] for k in i[1:]]})[r] = E[i].tolist()
    for a in ax:
        a.axhline(const, color=GREY, ls=(0, (5, 2)), lw=1)
        a.set(ylim=(0, 7), yticks=(0, 2, 4, 6))
        a.grid(True)
    ax[0].set_ylabel("RR MAE (br/min)")
    fig.legend([Line2D([], [], color=COL[r], marker="o", ms=3, mec="w", mew=.6, lw=1.3) for r in RADAR_LIST],
               ["Novelda 7.3 GHz", "UMAIN 4.6 GHz", "FMCW 79 GHz"], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.52, 1.02))
    fig.savefig(f"{out}/rr_curves.pdf")
    json.dump({**J, "constant": const}, open(f"{out}/rr_curves.json", "w"), indent=1)


def band(x, lo, hi, closed=True):
    x = np.asarray(x, float)
    X, f = np.fft.rfft(x - x.mean(-1, keepdims=True)), np.arange(x.shape[-1] // 2 + 1) * FS / x.shape[-1]
    return np.fft.irfft(X * ((f > lo - 1e-9) & (f < hi + (1e-9 if closed else -1e-9))), n=x.shape[-1])


def best_lag(a, b):
    """rows of a, b -> largest |r| over shifts of up to LAG samples (overlapping part), its sign and the shift"""
    R = []
    for s in range(-LAG, LAG + 1):
        x, y = (a[:, s:], b[:, :b.shape[1] - s]) if s >= 0 else (a[:, :s], b[:, -s:])
        x, y = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
        R.append((x * y).sum(1) / np.sqrt((x * x).sum(1) * (y * y).sum(1)))
    R = np.array(R)
    i = np.abs(R).argmax(0)
    r = R[i, np.arange(len(i))]
    return np.abs(r), np.sign(r), i - LAG


def cardiac(disp, k0):
    out = []
    for s in range(0, len(disp), 64):
        d, k = torch.as_tensor(disp[s:s + 64].astype(np.float32)), torch.as_tensor(k0[s:s + 64])
        S, f = spectrum(d[torch.arange(len(d)), k][:, None], FS)
        rate = f[(S[:, 0] * bp_weight(f, *RR_BAND) * ((f >= RR_BAND[0]) & (f <= RR_BAND[1]))).argmax(-1)]
        out.append(pca1(torch.as_tensor(band(remove_breathing(d, rate).numpy(), .7, 3), dtype=torch.float32)).numpy())
    return np.concatenate(out)


def waveforms(out):
    Z = {r: np.load(f"{ROOT}/data/{r}_w40_s2_best.npz", allow_pickle=True) for r in RADAR_LIST}
    A = Z["novelda"]
    who, lab, g = A["subject"], np.isfinite(A["rr"]), np.random.RandomState(0)
    other = np.array([g.choice(np.flatnonzero(who != w)) for w in who])
    ref = {"resp": band(A["resp"], .1, .6, False), "card": band(A["ppg"], .7, 3)}
    order, name = ["fmcw", "novelda", "umain"], {"fmcw": "FMCW 79 GHz", "novelda": "Novelda 7.25 GHz", "umain": "UMAIN 4.6 GHz"}
    fig = plt.figure(figsize=(7.155, 3.698))
    G = fig.add_gridspec(3, 2, left=.008, right=.7325, top=.835, bottom=.105, wspace=.25, hspace=.25, width_ratios=[1.482, 1])
    t, J, X, null = np.arange(800) / FS, {}, {}, {"resp": [], "card": []}
    for r in order:
        k0 = Z[r]["chest_k"].astype(np.int64)
        X[r] = {"resp": band(Z[r]["disp"][np.arange(len(k0)), k0], .1, .6, False), "card": cardiac(Z[r]["disp"], k0)}
        J[r] = {}
        for v, w in (("resp", RESP), ("card", CARD)):
            use = lab if v == "resp" else np.ones(len(lab), bool)
            q, sign, lag = best_lag(X[r][v], ref[v])
            null[v].append(best_lag(X[r][v], ref[v][other])[0][use])
            J[r][v] = dict(example=float(q[w]), lag_s=float(lag[w] / FS), sign=int(sign[w]), box=np.percentile(q[use], [25, 50, 75]).tolist(),
                           median_all_824=float(np.median(q)), windows=int(use.sum()))
            X[r][v + "_box"] = q[use]
    J["null"] = {v: dict(box=np.percentile(np.concatenate(null[v]), [25, 50, 75]).tolist()) for v in null}
    beats = A["beat_t"][CARD]
    beats = beats[np.isfinite(beats)]
    for i, r in enumerate(order):
        for j, (v, w, t0, t1) in enumerate((("resp", RESP, 0, 40), ("card", CARD, 22, 32))):
            a, x, y, e = fig.add_subplot(G[i, j]), X[r][v][w], ref[v][w], J[r][v]
            m, tx = (t >= t0) & (t <= t1), t - e["lag_s"]
            mx = (tx >= t0) & (tx <= t1)
            x, tx = e["sign"] * x[mx], tx[mx]
            unit = (lambda u: u / np.std(u)) if j == 0 else (lambda u: 2 * (u - u.min()) / np.ptp(u) - 1)
            a.plot(tx, unit(x), color=COL[r], lw=1.4)
            a.plot(t[m], unit(y[m]), color="#0b0b0b", lw=.9, ls=(0, (4, 2)) if j == 0 else (0, (5, 1.5, 1, 1.5)))
            a.set(xlim=(t0, t1), yticks=[], ylim=(-3.4, 3.4) if j == 0 else (-1.5, 1.7))
            a.spines["left"].set_visible(False)
            a.xaxis.set_major_locator(MultipleLocator(5 if j == 0 else 2))
            a.grid(True, axis="x")
            txt = f"{name[r]}   $|r|$ = {e['example']:.2f}" if j == 0 else f"$|r|$ = {e['example']:.2f}"
            a.text(.01, .97 if j == 0 else .03, txt, transform=a.transAxes, color=COL[r], va="top" if j == 0 else "bottom", size=8,
                   bbox=dict(fc="w", ec="none", pad=.6, alpha=.85), zorder=5)
            if j:
                b = beats[(beats >= t0) & (beats <= t1)]
                a.plot(b, np.full(len(b), 1.5), "|", color="#0b0b0b", ms=5, mew=.9)
            if i < 2:
                a.set_xticklabels([])
            else:
                a.set_xlabel("time (s)")
            if i == 0:
                a.set_title("respiration: radar vs. depth camera" if j == 0 else f"heartbeat: radar vs. PPG, HR {A['hr'][CARD]:.0f} bpm")
    for v, title, y0 in (("resp", "respiration, labelled windows", .537), ("card", "heartbeat, all windows", .105)):
        a = fig.add_axes([.805, y0, .176, .298])
        data = [X[r][v + "_box"] for r in order] + [np.concatenate(null[v])]
        b = a.boxplot(data, vert=False, widths=.62, showfliers=False, patch_artist=True, medianprops=dict(color="#0b0b0b", lw=1.1),
                      whiskerprops=dict(color="#0b0b0b", lw=1), capprops=dict(color="#0b0b0b", lw=1), boxprops=dict(lw=.8))
        for p, c in zip(b["boxes"], [COL[r] for r in order] + [GREY]):
            p.set(facecolor=c, edgecolor=c, alpha=.55)
        a.set(xlim=(0, 1), xticks=(0, .5, 1), ylim=(4.5, .5), title=title)
        a.set_yticks(range(1, 5), ["FMCW", "Novelda", "UMAIN", "null"])
        a.grid(True, axis="x")
        if v == "card":
            a.set_xlabel("max $|r|$ with reference")
    H = [Line2D([], [], color=COL[r], lw=1.4) for r in order] + [
        Line2D([], [], color="#0b0b0b", lw=.9, ls=(0, (4, 2))), Line2D([], [], color="#0b0b0b", lw=.9, ls=(0, (5, 1.5, 1, 1.5))),
        Line2D([], [], color="#0b0b0b", marker="|", ls="", ms=6, mew=.9), Patch(fc=GREY, alpha=.55)]
    T = [f"radar: {name[r]}" for r in order] + ["depth camera (breathing ref.)", "finger PPG (cardiac ref.)", "PPG beats",
                                                "null: another subject's reference"]
    fig.legend(H, T, loc="upper left", ncol=4, frameon=False, bbox_to_anchor=(.03, 1.005), columnspacing=1.2, labelspacing=.3, handlelength=2.2)
    fig.savefig(f"{out}/waveforms.pdf")
    json.dump(J, open(f"{out}/waveforms.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="+", default=["rr_curves", "waveforms"], choices=["rr_curves", "waveforms"])
    a = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(a.out, exist_ok=True)
    for n in a.only:
        globals()[n](a.out)
        print("wrote", os.path.join(a.out, n + ".pdf"))
