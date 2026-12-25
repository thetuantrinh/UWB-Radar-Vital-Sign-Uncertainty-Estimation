"""The five other figures drawn from data: dataset (paper, fig:dataset) and, in the supplement, noise_gallery, heatmap_delta,
eta_collapse and hr_person. CPU, about 30 s.
    python experiments/extra_figures.py --out DIR [--only dataset ...]
Also writes DIR/<name>.json with the plotted numbers (the window index is the only link to a recording; no names).
Rewritten on 25 Dec 2026; the original scripts are lost. Settings inferred from the published files (check_extra.py):
  dataset        window 26 of data/<radar>_w40_s2_best.npz (the only one with RR 18.0 and HR 67.0). (a) stored displacement minus
                 the mean of each bin, colour limit = 99th percentile of its absolute value; (b) chest bin 0.1-3 Hz / SD
  noise_gallery  the same window, degraded alone with torch seed 3; spectrum: Hann window, 8 x zero-padding, 0 dB = its maximum
  heatmap_delta  level number n//2 of the n levels; RR: best-SNR-bin FFT; HR: the variant with the lowest clean error on
                 each radar. The published numbers are differences of MAEs rounded to 0.01 first; here only the result is rounded
  eta_collapse   eta = kappa x level x |mean of z| / sqrt(P) of the chest bin (kappa 0.72 gain, 0.50 phase), one noise draw (that of
                 the survey), bins of 0.25 decades from 10^-2.5 with at least 20 windows, drawn at the median eta of the bin
  hr_person      participants S1-S17 in the order of their mean HR (not the codes S01-S17 of the released files)
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

from common import RADAR_LIST, ROOT
from figures import CMAP, COL, GREY, INK, VIOLET                                          # also sets the rcParams of the paper
from classical_tables import Survey
from hr_table import HR
from radarnoise.constants import FS_OUT, RADARS
from radarnoise.demod import demodulate
from radarnoise.estimators import spectrum
from radarnoise.noise import NOISES, apply

WINDOW, SEED, BLACK, RED, AMBER = 26, 3, "#0b0b0b", "#e34948", "#c98500"
DASH = (0, (3.7, 1.6))
load = lambda r: np.load(f"{ROOT}/data/{r}_w40_s2_best.npz", allow_pickle=True)


def page(w, h):
    """figure of w x h points and a function that places axes at page coordinates (left, top, right, bottom)"""
    fig = plt.figure(figsize=(w / 72, h / 72))
    return fig, lambda x0, y0, x1, y1, **k: fig.add_axes([x0 / w, 1 - y1 / h, (x1 - x0) / w, (y1 - y0) / h], **k)


def dataset(out):
    fig, at = page(514.318, 217.875)
    t, J, B = np.arange(800) / FS_OUT, {"window": WINDOW}, []
    for x0, r, name, step in ((39.27, "fmcw", "FMCW 79 GHz", .6), (172.11, "novelda", "Novelda 7.25 GHz", 2),
                              (304.95, "umain", "UMAIN 4.6 GHz", 4)):
        Z = load(r)
        d, k = Z["disp"][WINDOW].astype(float), int(Z["chest_k"][WINDOW])
        d -= d.mean(1, keepdims=True)
        lim = np.percentile(np.abs(d), 99)
        a = at(x0, 12.24, x0 + 90.21, 73.03)
        im = a.imshow(d, aspect="auto", cmap=CMAP, vmin=-lim, vmax=lim, extent=(0, 40, 15.5, -.5), interpolation="nearest")
        a.axhline(k, color=BLACK, lw=.6, ls=":")
        a.annotate("chest", (1.0, k), (1.05, k), xycoords=a.get_yaxis_transform(), textcoords=a.get_yaxis_transform(), va="center",
                   fontsize=8, color=BLACK, arrowprops=dict(arrowstyle="-|>,head_width=.2,head_length=.4", lw=.6, color=BLACK,
                                                            mutation_scale=6, shrinkA=0, shrinkB=0))
        a.set(xticks=(0, 20, 40), yticks=(0, 10))
        a.set_xlabel("time (s)", color=BLACK, fontsize=9)
        a.set_title(name, color=COL[r], weight="bold", pad=3)
        if r == "fmcw":
            a.set_ylabel("range bin", color=BLACK, fontsize=9)
        c = fig.colorbar(im, cax=at(x0, 98.4, x0 + 90.21, 101.72), orientation="horizontal", ticks=(-step, 0, step))
        c.outline.set_visible(False)
        c.ax.grid(True)
        c.ax.tick_params(length=2)
        c.ax.text(1.03, .4, "mm", transform=c.ax.transAxes, va="center", fontsize=8, color=BLACK)
        X, f = np.fft.rfft(d[k]), np.fft.rfftfreq(800, 1 / FS_OUT)
        x = np.fft.irfft(X * ((f > .1 - 1e-9) & (f < 3 + 1e-9)), n=800)
        B.append((x / x.std(), COL[r], {"fmcw": "FMCW", "novelda": "Novelda", "umain": "UMAIN"}[r]))
        J[r] = dict(chest_bin=k, limit_mm=float(lim))
    J.update(rr=float(Z["rr"][WINDOW]), hr=float(Z["hr"][WINDOW]))
    sd = lambda v: (v - v.mean()) / v.std()
    B += [(sd(Z["resp"][WINDOW].astype(float)), INK, "depth cam."), (.8 * sd(Z["ppg"][WINDOW].astype(float)), VIOLET, "PPG, beats")]
    a = at(39.27, 122.51, 508.16, 192.42)
    for i, (x, c, n) in enumerate(B):
        a.plot(t, x + 4.2 * (4 - i), color=c, lw=.6 if i == 4 else .9)
    beats = Z["beat_t"][WINDOW]
    beats = beats[np.isfinite(beats) & (beats >= 0) & (beats <= 40)]
    a.plot(beats, np.full(len(beats), 1.9), "|", color=BLACK, ms=5, mew=.8)
    a.set_yticks([4.2 * (4 - i) for i in range(5)], [n for *_, n in B])
    for l, (_, c, _) in zip(a.get_yticklabels(), B):
        l.set_color(c)
    a.tick_params(axis="y", length=0, pad=2)
    a.spines["left"].set_visible(False)
    a.set(xlim=(0, 40), xticks=range(0, 41, 5))
    a.grid(True, axis="x")
    a.set_xlabel("time (s)", color=BLACK, fontsize=9)
    T = lambda y, s, c=BLACK: fig.text(437.8 / 514.318, 1 - y / 217.875, s, fontsize=8, color=c, va="top", linespacing=1.16)
    T(12.6, "(a) one 40-s window,\n16 range bins per\nradar (displacement)", INK)
    T(49.1, f"labels of this window:\nRR {J['rr']:.1f} br/min\nHR {J['hr']:.1f} bpm")
    fig.text(39.27 / 514.318, 1 - 119.2 / 217.875, "(b) chest-bin signals of the three radars (band-passed, normalized) and the "
             "reference sensors", fontsize=9, style="italic", color=INK)
    J["beats"] = beats.tolist()
    fig.savefig(f"{out}/dataset.pdf")
    return J


GALLERY = [("clean", 0, "clean"), ("thermal", 0, "thermal noise, SNR 0 dB"), ("impulsive", .03, "impulsive EMI, 0.03/frame"),
           ("interference", 0, "interfering tone, SIR 0 dB"), ("phase_noise", .3, r"slow-time phase drift, 0.3 rad/$\sqrt{\mathrm{s}}$"),
           ("gain_drift", .5, "gain drift, 0.5"), ("frame_loss", .2, "frame loss 20 % (harmless)"),
           ("moving_clutter", 1, "moving clutter, ratio 1"), ("body_motion", 2, "body motion, 2 mm"),
           ("vibration_rr", 1, "RR-band vibration, 1 mm (silent)")]


def noise_gallery(out):
    Z = load("novelda")
    z, k = torch.as_tensor(Z["iq"][WINDOW:WINDOW + 1]), int(Z["chest_k"][WINDOW])
    ctx, X, J = dict(k0=torch.tensor([k]), lam=RADARS["novelda"]["wavelength_m"], fs=FS_OUT), [], {"window": WINDOW, "seed": SEED}
    for g, level, _ in GALLERY:
        x = z if g == "clean" else apply(g, z.clone(), level, torch.Generator().manual_seed(SEED), ctx)
        d = torch.nan_to_num(demodulate("novelda", x).float(), 0.)[0, k]
        S, f = spectrum(d[None], FS_OUT)
        X.append((x[0, k].numpy(), (d - d.mean()).numpy(), 20 * np.log10(S[0].numpy() / S[0].max().item() + 1e-12)))
        J[g] = dict(level=level, sd_mm=float(X[-1][1].std()), r_with_clean=float(np.corrcoef(X[-1][1], X[0][1])[0, 1]))
    fig, at = page(514.318, 238.357)
    c, d0, s0 = X[0]
    m, half, t, f = c.mean(), 1.6 * np.abs(c - c.mean()).max(), np.arange(800) / FS_OUT, f.numpy()
    f = f[f < 2.505]
    for i, ((g, _, name), (x, d, s)) in enumerate(zip(GALLERY, X)):
        dx, y0, last, col = 269.11 * (i // 5), 41.8475 * (i % 5), i % 5 == 4, COL["novelda"] if g == "clean" else RED
        a = at(2.16 + dx, 14.53 + y0, 29.9 + dx, 42.27 + y0)
        a.plot(c.real, c.imag, color=GREY, lw=.5)
        a.plot(x.real, x.imag, color=col, lw=.6 if g == "clean" else .4, alpha=1 if g == "clean" else .8)
        a.set(xlim=(m.real - half, m.real + half), ylim=(m.imag - half, m.imag + half), xticks=(), yticks=())
        for s_ in a.spines.values():
            s_.set(visible=True, color="#e4e3df")
        b = at(40.71 + dx, 12.3 + y0, 166.19 + dx, 44.49 + y0)
        b.plot(t, d0, color=GREY, lw=.7)
        b.plot(t, d, color=col, lw=.8 if g == "clean" else .7)
        b.set(xlim=(0, 40), ylim=(-5.067, 8.877), xticks=range(0, 41, 10), yticks=())             # mm, read from the published file
        b.text(.006, .985, name, transform=b.transAxes, va="top", fontsize=8, color=BLACK,
               bbox=dict(fc="w", ec="none", pad=.4))
        e = at(177 + dx, 12.3 + y0, 243.05 + dx, 44.49 + y0)
        e.plot(f, s0[:len(f)], color=GREY, lw=.7)
        e.plot(f, s[:len(f)], color=col, lw=.8)
        for v, h, n in ((Z["rr"][WINDOW] / 60, COL["fmcw"], "RR"), (Z["hr"][WINDOW] / 60, VIOLET, "HR")):
            e.axvline(v, color=h, ls=DASH, lw=.8)
            if i == 0:
                e.text(v + .05, -1.5, n, color=h, fontsize=8, va="top")
        e.set(xlim=(0, 2.5), ylim=(-45, 6), xticks=(1, 2), yticks=(-40, -20, 0))
        e.grid(True)
        b.grid(True, axis="x")
        for q, n in ((b, "time (s)"), (e, "frequency (Hz)")):
            q.set_xlabel(n if last else "", color=BLACK, fontsize=9)
            if not last:
                q.set_xticklabels([])
        if i != 4:
            e.set_yticklabels([])
        if i % 5 == 0:
            for q, n, p in ((a, "IQ", 2), (b, "displacement (grey: clean)", 2), (e, "spectrum (dB)", 2)):
                q.set_title(n, color=INK, pad=p)
    fig.savefig(f"{out}/noise_gallery.pdf")
    return J


HEAT = {"phase_noise": "phase drift", "iq_imbalance": "IQ imbalance", "multipath": "slow-time echo", "vibration_hr": "vibration (HR band)",
        "vibration_rr": "vibration (RR band)", "crop": "short window"}


def heatmap_delta(out):
    fig, at = page(252.181, 297.924)
    W, J, rows = {r: Survey(r) for r in RADAR_LIST}, {}, list(NOISES) + ["crop"]
    for x0, v, unit, lim, step in ((70.55, "rr", "br/min", 4, 2.5), (162.9, "hr", "bpm", 12, 10)):
        V, est = np.zeros((len(rows), 3)), {}
        for j, (r, s) in enumerate(W.items()):
            mae = lambda c="clean|0": np.nanmean(s.err(est[r], c))
            est[r] = "rr_fft_snr" if v == "rr" else min(s.names(v), key=lambda e: np.nanmean(s.err(e)))
            for i, g in enumerate(rows):
                l = s.levels(g)
                V[i, j] = mae(l[len(l) // 2]) - mae()
        a = at(x0, 21.6, x0 + 87.12, 252.4)
        im = a.imshow(V, aspect="auto", cmap=CMAP, vmin=-lim, vmax=lim)
        for i, j in np.ndindex(V.shape):
            q = f"{V[i, j]:+.1f}"
            a.text(j, i, "0" if q[1:] == "0.0" else q, ha="center", va="center", fontsize=8, color="w" if abs(V[i, j]) > .62 * lim else BLACK)
        for y in (3.5, 6.5, 9.5, 13.5, 16.5):
            a.axhline(y, color="w", lw=1.6)
        a.set_xticks(range(3), ["Nov.", "UMA.", "FMCW"])
        a.set_yticks(range(len(rows)), [HEAT.get(g, g.replace("_", " ")) for g in rows] if v == "rr" else [""] * len(rows))
        a.tick_params(length=0)
        a.spines[:].set_visible(False)
        a.set_title(f"{v.upper()}: ΔMAE\n({unit})", color=BLACK, pad=2)
        c = fig.colorbar(im, cax=at(x0, 267.72, x0 + 87.12, 272.56), orientation="horizontal", ticks=(-step, 0, step))
        c.outline.set_visible(False)
        c.set_label(f"ΔMAE ({unit})", color=BLACK, fontsize=9)
        J[v] = dict(estimator=est, delta={g: V[i].round(4).tolist() for i, g in enumerate(rows)})
    fig.savefig(f"{out}/heatmap_delta.pdf")
    return J


def eta_collapse(out):
    fig, at = page(249.287, 134.709)
    A, J = [at(24.16, 12.3, 131.36, 106.55)], {}
    A.append(at(139.93, 12.3, 247.13, 106.55, sharey=A[0]))
    for r, name in (("novelda", "Novelda"), ("umain", "UMAIN")):
        Z, s = load(r), Survey(r)
        w, ok = np.argsort(np.argsort(s.index)), np.isfinite(s.Y["rr"])                    # survey order -> order of the data file
        assert np.allclose(Z["rr"][w], s.Y["rr"], equal_nan=True) and np.allclose(Z["hr"][w], s.Y["hr"])
        z = Z["iq"][w, Z["chest_k"][w].astype(int)]
        m = z.mean(1)
        ratio = (np.abs(m) / np.sqrt((np.abs(z - m[:, None]) ** 2).mean(1)))[ok]                 # |c| / sqrt(P)
        for a, g, kappa in zip(A, ("gain_drift", "phase_noise"), (.72, .5)):
            L = s.levels(g)
            eta = np.concatenate([kappa * float(l.split("|")[1]) * ratio for l in L])
            d = np.concatenate([(s.err("rr_fft_snr", l) - s.err("rr_fft_snr"))[ok] for l in L])
            b = np.floor((np.log10(eta) + 2.5) / .25)
            keep = [i for i in np.unique(b) if i >= 0 and (b == i).sum() >= 20]
            x, y = [np.median(eta[b == i]) for i in keep], [d[b == i].mean() for i in keep]
            a.plot(x, y, "-o", color=COL[r], lw=1, ms=3, label=name)
            J.setdefault(g, {})[r] = dict(eta=list(map(float, x)), delta=list(map(float, y)), n=[int((b == i).sum()) for i in keep])
    for a, t in zip(A, ("gain drift", "phase drift")):
        a.axvline(1, color=GREY, ls=DASH, lw=.8)
        a.axhline(0, color="k", ls=":", lw=.8)
        a.set_xscale("log")
        a.set_title(t)
        a.set_xlabel(r"$\eta$ per window", color=BLACK, fontsize=9)
        a.set_yticks((0, 2, 4, 6))
        a.grid(True)
    A[0].set_ylabel("ΔMAE (br/min)", color=BLACK, fontsize=9)
    A[1].tick_params(labelleft=False)
    A[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.savefig(f"{out}/eta_collapse.pdf")
    return J


def hr_person(out):
    H = HR()
    rule = np.where(H.E < 60, H.peaks(H.S4, H.E, 6), H.peaks(H.S6, H.E, 6))[H.inv]
    by = lambda v: np.array([v[H.s == i].mean() for i in range(H.s.max() + 1)])
    order = np.argsort(by(H.y))
    fig, at = page(250.731, 161.753)
    a, J = at(27.25, 14.02, 248.57, 135.98), {"mean_hr": by(H.y)[order].tolist()}
    for dx, p, k, n in ((-.22, H.constant(), dict(marker="s", ms=3.6, mfc="w", mec=BLACK, mew=.9), "Constant"),
                        (0, H.gated()[0], dict(marker="o", ms=3.8, color=AMBER, mec="w", mew=.4), "Fixed p6 + gate"),
                        (.22, rule, dict(marker="D", ms=3.8, color=RED, mec="w", mew=.4), "Enrolment rule*")):
        y = by(np.abs(p - H.y))[order]
        a.plot(np.arange(len(y)) + dx, y, ls="", label=n, **k)
        J[n] = y.tolist()
    a.set_xticks(range(len(order)), [f"S{i + 1}" for i in range(len(order))], rotation=90)
    a.set(xlim=(-.6, 16.6), ylim=(0, 25), yticks=range(0, 26, 5))
    a.tick_params(axis="x", length=0)
    a.grid(True)
    lo, hi = J["mean_hr"][0], J["mean_hr"][-1]
    a.set_xlabel(rf"subject, ordered by mean HR ({lo:.0f} $\rightarrow$ {hi:.0f} bpm)", color=BLACK, fontsize=9)
    a.set_ylabel("HR MAE (bpm)", color=BLACK, fontsize=9)
    for x, l in zip((50.97, 100.21, 171.05), a.get_lines()):                             # legend above the axes, page coordinates
        fig.add_artist(Line2D([x / 250.731], [1 - 8.16 / 161.753], ls="", marker=l.get_marker(), ms=l.get_markersize(), mew=l.get_mew(),
                              mfc=l.get_mfc(), mec=l.get_mec()))
        fig.text((x + 8.03) / 250.731, 1 - 10.9 / 161.753, l.get_label(), fontsize=8)
    fig.savefig(f"{out}/hr_person.pdf")
    return J


FIGS = dict(dataset=dataset, noise_gallery=noise_gallery, heatmap_delta=heatmap_delta, eta_collapse=eta_collapse, hr_person=hr_person)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="+", choices=list(FIGS), default=list(FIGS))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for n in a.only:
        J = FIGS[n](a.out)
        with open(f"{a.out}/{n}.json", "w") as f:
            json.dump(J, f, indent=1)
        plt.close("all")
        print(n, "written", flush=True)


if __name__ == "__main__":
    main()
