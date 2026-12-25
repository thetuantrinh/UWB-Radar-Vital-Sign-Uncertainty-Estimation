"""Result figures that depend on the networks, in the layout of the previous version, from the saved predictions (CPU).
    python experiments/figures.py --out DIR [--src r2|r1] [--only NAME ...] [--cache FILE]
--src r1 redraws the figures of the previous version, as a test of this code. Schematic figures and figures of the
classical estimators alone are not redrawn. The cache is shared with tables.py.
"""
import argparse
import os
import pickle
import re
import shutil
import subprocess
import tempfile
import zlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from common import PREVIOUS
from tabledata import NAMES, RADAR_LIST, ROOT, TITLE, Data
from tables import Tables

COL = {"novelda": "#2a78d6", "umain": "#eb6834", "fmcw": "#1baf7a"}
MCOL = {"mc": ("#2a78d6", "o", "MC dropout"), "ens": ("#eb6834", "s", "Deep ensemble"), "der": ("#1baf7a", "D", "Evidential")}
INK, GRID, GREY, VIOLET = "#52514e", "#e4e3df", "#8a8984", "#4a3aa7"
CMAP = LinearSegmentedColormap.from_list("div", ["#1c539c", "#2a61a7", "#4079be", "#568fd4", "#6ba5ea", "#8ab7ec", "#adcaec",
                                                 "#cedcec", "#f0efec", "#f0d6d0", "#efbbb2", "#efa395", "#ed897a", "#dc6f64",
                                                 "#ca5750", "#b83e3c", "#a92a2b"])                 # symmetric about zero
UNIT = {"rr": "br/min", "hr": "bpm"}
FIGNAME = {**NAMES, "body_motion": "body motion"}
XLAB = {"thermal": "SNR (dB)", "phase_noise": r"rad/$\sqrt{\mathrm{s}}$", "gain_drift": "relative SD", "body_motion": "mm",
        "vibration_rr": "mm", "vibration_hr": "mm", "range_offset": "bins", "interference": "SIR (dB)", "moving_clutter": "ratio"}
TOP = {**FIGNAME, "phase_noise": "slow-time phase drift", "vibration_rr": "RR-band vibration", "vibration_hr": "HR-band vibration"}
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 9,
                     "axes.edgecolor": INK, "axes.linewidth": .8, "xtick.color": INK, "ytick.color": INK, "axes.labelsize": 8.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "grid.color": GRID, "grid.linewidth": .5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "pdf.fonttype": 42,
                     "axes.titlepad": 4, "axes.labelpad": 2})


def response(T, r, g, v):
    """increase of the ensemble MAE and log2 ratio of the mean aleatoric / epistemic SD, most severe level vs. clean"""
    c, d = T.lab(r, "ens", "best", v), T.lab(r, "ens", T.D.severe(g), v)
    return [d["err"].mean() - c["err"].mean(), *(np.log2(d[k].mean() / c[k].mean()) for k in "ae")]


def dual(T, v="rr"):
    fig, ax = plt.subplots(1, 3, figsize=(3.493, 3.65))
    fig.subplots_adjust(left=.205, right=.995, top=.905, bottom=.17, wspace=.06)
    V = np.array([[response(T, r, g, v) for r in RADAR_LIST] for g in NAMES])                 # degradation x radar x 3
    for k, (a, lim, t) in enumerate(zip(ax, (4 if v == "rr" else 8, 1.5, 1.5),
                                        (f"ΔMAE\n({UNIT[v]})", "log$_2$ ratio\n$\\sigma_{\\mathrm{ale}}$",
                                         "log$_2$ ratio\n$\\sigma_{\\mathrm{epi}}$"))):
        im = a.imshow(V[..., k], cmap=CMAP, vmin=-lim, vmax=lim, aspect="auto")
        for (i, j), x in np.ndenumerate(V[..., k]):
            s = f"{x:+.1f}".replace("-", "−")
            a.text(j, i, "0" if s[1:] == "0.0" else s, ha="center", va="center", color="w" if abs(x) > .62 * lim else "k", size=8)
        a.set_title(t)
        a.set_xticks(range(3), list("NUF"))
        a.set_yticks(range(17), FIGNAME.values() if k == 0 else [])
        a.tick_params(length=0)
        a.spines[:].set_visible(False)
        b = a.get_position()
        c = fig.colorbar(im, cax=fig.add_axes([b.x0 + .15 * b.width, .095, .7 * b.width, .022]), orientation="horizontal",
                         ticks=[-lim, 0, lim])
        c.outline.set_visible(False)
        c.ax.set_xticklabels([f"{x:g}".replace("-", "−") for x in (-lim, 0, lim)])
        c.ax.tick_params(length=2, pad=1)
        c.set_label(f"ΔMAE ({UNIT[v]})" if k == 0 else "log$_2$ ratio (–)", labelpad=1, size=8)
    return fig


def fusion(T, v="rr"):
    fig, ax = plt.subplots(1, 3, figsize=(3.493, 3.609), sharey=True)
    fig.subplots_adjust(left=.205, right=.985, top=.81, bottom=.105, wspace=.1)
    lab = lambda x, s: T.lab(x, "ens", s, v)
    for j, (a, r) in enumerate(zip(ax, RADAR_LIST)):
        for i, g in enumerate(NAMES):
            L = [lab(x, T.D.severe(g) if x == r else "best") for x in RADAR_LIST]
            P, U, y = np.array([d["p"] for d in L]), np.array([d["u"] for d in L]), L[0]["y"]
            e = [np.abs(x - y).mean() for x in (P[j], P.mean(0), T.ivw(P, U)[0])]
            a.plot(e[0], i, "|", color=GREY, ms=7, mew=1.2)
            a.plot(e[1], i, "o", color=COL["fmcw"], ms=4, mec="w", mew=.6)
            a.plot(e[2], i, "D", color=VIOLET, ms=3.6, mec="w", mew=.6)
        a.set_title(f"{TITLE[r]}\ndegraded")
        a.grid(True)
        a.tick_params(axis="y", length=0)
        lo, hi = a.get_xlim()
        a.set_xlim((.6, 5.2) if v == "rr" else (7.5, 15.5))
        assert a.get_xlim()[0] <= lo and hi <= a.get_xlim()[1] + .3, (r, lo, hi)
        a.xaxis.set_major_locator(plt.FixedLocator([1, 3, 5] if v == "rr" else [10, 15]))
    ax[0].set_yticks(range(17), FIGNAME.values())
    ax[0].set_ylim(16.8, -.8)
    ax[1].set_xlabel(f"{v.upper()} MAE ({UNIT[v]})")
    h = [Line2D([], [], marker=m, color=c, ls="", ms=s, mew=w, label=t) for m, c, s, w, t in
         (("|", GREY, 6, 1.2, "degraded radar alone"), ("o", COL["fmcw"], 3.5, 0, "mean fusion"), ("D", VIOLET, 3.2, 0, "uncertainty-weighted"))]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(.19, 1.01), ncol=2, frameon=False, handletextpad=.2, columnspacing=1.2,
               labelspacing=.3)
    return fig


def coverage(T, v="rr"):
    G = ("thermal", "phase_noise", "gain_drift", "body_motion", "vibration_rr", "range_offset") if v == "rr" else \
        ("thermal", "interference", "moving_clutter", "phase_noise", "body_motion", "vibration_hr")
    fig, ax = plt.subplots(1, 6, figsize=(7.147, 1.95), sharey=True)
    fig.subplots_adjust(left=.057, right=.997, top=.80, bottom=.245, wspace=.11)
    for a, g in zip(ax, G):
        S = ["best"] + [f"{g}:{l}" for l in T.D.levels[g]]
        a.axhline(.95, color=GREY, ls=(0, (5, 2)), lw=1)
        for m, (c, k, _) in MCOL.items():
            y = [np.mean([(d["err"] <= d["h"]).mean() for r in RADAR_LIST for d in [T.lab(r, m, s, v)]]) for s in S]
            a.plot(range(len(S)), y, color=c, marker=k, ms=4 if k != "D" else 3.6, mec="w", mew=.7, lw=1.3)
        a.set_xticks(range(len(S)), ["C"] + [f"{float(l):g}".replace("-", "−") for l in T.D.levels[g]], rotation=90)
        a.set_title(TOP[g])
        a.set_xlabel(XLAB[g])
        a.grid(True)
    ax[0].set_ylim((.5, 1.0) if v == "rr" else (.75, 1.0))
    ax[0].yaxis.set_major_locator(MultipleLocator(.1))
    ax[0].set_ylabel(f"{v.upper()} coverage")
    h = [Line2D([], [], color=c, marker=k, ms=3.5, lw=1.3, mec="w", mew=.5, label=t) for c, k, t in MCOL.values()]
    h.append(Line2D([], [], color=GREY, ls=(0, (5, 2)), lw=1, label="95% target"))
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(.5, 1.04), columnspacing=2.5)
    return fig


def conditions(T):
    M = T.D.M
    S = {"0.5 m": np.isclose(M["distance"], .5), "1.5 m": np.isclose(M["distance"], 1.5), "facing": M["angle"] == 0,
         "turned 45°": M["angle"] != 0, "still": M["activity"] == "still", "phone use": M["activity"] == "phone"}
    fig, ax = plt.subplots(2, 2, figsize=(7.117, 3.182), sharex=True)
    fig.subplots_adjust(left=.057, right=.995, top=.86, bottom=.135, wspace=.17, hspace=.24)
    for j, v in enumerate(("rr", "hr")):
        for i, k in enumerate(("err", "e")):
            a = ax[i, j]
            for b, r in enumerate(RADAR_LIST):
                d = T.D.get(r, "ens", "test", v)
                x, ok = np.abs(d["p"] - T.D.Y[v]) if k == "err" else d["e"], np.isfinite(T.D.Y[v])
                a.bar(np.arange(6) + .27 * (b - 1), [x[s & ok].mean() for s in S.values()], .27, color=COL[r], label=TITLE[r])
            a.grid(True, axis="y")
            a.set_ylabel(("MAE" if k == "err" else r"$\sigma_{\mathrm{epi}}$") + f" ({UNIT[v]})")
        ax[0, j].set_title(v.upper())
        ax[1, j].set_xticks(range(6), S, rotation=30, ha="right")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, columnspacing=2.5)
    return fig


def sparsification(T):
    fig, ax = plt.subplots(1, 2, figsize=(3.487, 3.067))
    fig.subplots_adjust(left=.115, right=.99, top=.78, bottom=.125, wspace=.42)
    keep = np.linspace(1, .1, 46)
    for a, v in zip(ax, ("rr", "hr")):
        for r in RADAR_LIST:
            d = T.lab(r, "ens", "test", v)
            for key, ls, lw in (("u", "-", 1.3), ("e", ":", 1.3), ("err", (0, (3.7, 1.6)), .7)):
                e = d["err"][np.argsort(d[key], kind="stable")]
                a.plot(keep, [e[:max(1, round(len(e) * k))].mean() for k in keep], color=COL[r], ls=ls, lw=lw,
                       alpha=.6 if key == "err" else 1)
        a.invert_xaxis()
        a.set_xticks([1, .5])
        a.set_xlabel("fraction kept")
        a.set_ylabel(f"{v.upper()} MAE ({UNIT[v]})")
        a.grid(True)
    h = [Line2D([], [], color=COL[r], lw=1.3, label=TITLE[r]) for r in RADAR_LIST]
    h += [Line2D([], [], color=INK, lw=1.3, ls=l, label=t) for l, t in (("-", r"by $\sigma_{tot}$"), (":", r"by $\sigma_{epi}$"))]
    h.append(Line2D([], [], color=GREY, lw=.7, ls=(0, (3.7, 1.6)), label="oracle"))
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, columnspacing=1.2)
    return fig


def fused(D, v="rr"):
    """inverse-variance fusion of the three radars (ensemble), all test windows"""
    G = [D.get(r, "ens", "test", v) for r in RADAR_LIST]
    return Tables.ivw(np.array([d["p"] for d in G]), np.array([d["u"] for d in G]))[0]


def agreement(T):
    """The three panels of the heart-rate chain (lower row, right) do not depend on the networks: finish() copies them from
    the previous version of the figure."""
    D = T.D
    fig = plt.figure(figsize=(7.134, 3.545))
    axes = lambda i, j: fig.add_axes([(.057, .303, .548, .794)[j], (.603, .095)[i], .17, .343])
    full = lambda v: fused(D, v)
    P = [("rr", "RR: Novelda", D.get("novelda", "ens", "test")["p"], COL["novelda"], (0, 0)),
         ("rr", "RR: FMCW", D.get("fmcw", "ens", "test")["p"], COL["fmcw"], (0, 1)),
         ("rr", "RR: 3-radar fusion", full("rr"), VIOLET, (0, 2)), ("hr", "HR: network fusion", full("hr"), VIOLET, (1, 0))]
    for v, t, p, c, pos in P:
        a, y, w, lim = axes(*pos), D.Y[v], 2 if v == "rr" else 5, (4, 30) if v == "rr" else (40, 110)
        ok = np.isfinite(y)
        a.fill_between(lim, [lim[0] - w, lim[1] - w], [lim[0] + w, lim[1] + w], color=GRID, lw=0)
        a.plot(y[ok], p[ok], ".", color=c, ms=2, alpha=.18, mew=0, rasterized=True)
        a.plot(lim, lim, "k--", lw=.9)
        a.text(.04, .96, f"MAE {np.abs(p - y)[ok].mean():.2f}\n$r$ = {np.corrcoef(p[ok], y[ok])[0, 1]:.2f}", transform=a.transAxes, va="top")
        a.set(xlim=lim, ylim=lim, title=t, xlabel=f"reference ({UNIT[v]})", ylabel=f"estimated {v.upper()} ({UNIT[v]})" if pos[1] == 0 else "")
        a.xaxis.set_major_locator(MultipleLocator(10 if v == "rr" else 25))
        a.yaxis.set_major_locator(MultipleLocator(10 if v == "rr" else 20))
        a.grid(True)
    ok, p = np.isfinite(D.Y["rr"]), full("rr")
    a, m, d = axes(0, 3), ((p + D.Y["rr"]) / 2)[ok], (p - D.Y["rr"])[ok]
    s = 1.96 * d.std(ddof=1)
    a.plot(m, d, ".", color=VIOLET, ms=2, alpha=.18, mew=0, rasterized=True)
    for z, l in ((0, "-"), (-s, "--"), (s, "--")):
        a.axhline(d.mean() + z, color="k", lw=.9, ls=l)
    a.text(.97, .96, f"bias {d.mean():+.2f}\nLoA ±{s:.1f}".replace("-", "−"), transform=a.transAxes, va="top", ha="right")
    a.set(title="RR: fusion, Bland–Altman", xlabel="mean (br/min)", ylabel="estimate − reference (br/min)", ylim=(-15, 15), xlim=(10, 25))
    a.grid(True)
    return fig


def finish(path):
    """put the unchanged heart-rate panels of the previous figure (vector copy) into the redrawn one"""
    old = os.path.join(SOURCE, "agreement.pdf")
    with tempfile.TemporaryDirectory() as d:
        shutil.copy(path, os.path.join(d, "new.pdf"))
        # cut out the panels with cairo: text outside the cut is dropped, so no old value stays in the file as hidden text
        subprocess.run(["pdftocairo", "-pdf", "-r", "72", "-x", "127", "-y", "133", "-W", "387", "-H", "123", "-paperw", "387",
                        "-paperh", "387", "-noshrink", "-nocenter", old, os.path.join(d, "old.pdf")], check=True)
        with open(os.path.join(d, "x.tex"), "w") as fh:
            fh.write(r"\documentclass[border=0pt]{standalone}\usepackage{graphicx}\begin{document}\setlength{\unitlength}{1bp}"
                     r"\begin{picture}(513.65,255.2)\put(0,0){\includegraphics{new.pdf}}"
                     r"\put(127,-.8){\includegraphics[trim=0 0 0 264bp,clip]{old.pdf}}\end{picture}\end{document}")
        subprocess.run(["pdflatex", "-interaction=batchmode", "x.tex"], cwd=d, check=True, stdout=subprocess.DEVNULL)
        shutil.copy(os.path.join(d, "x.pdf"), path)


def scatter(x, y):
    """panel 7 of Fig. 1: opacity image (one pixel per window, 10 % opacity, axes 7-28 br/min) and its place in points"""
    n, dx, dy = 46.3968 / .72, (461.6172 - 464.4) / .72, (31.4802 - 40.2852) / .72                    # 100 dpi
    X, Y = (np.floor((v - 7) / 21 * n + d).astype(int) for v, d in ((x, dx + .5), (y, dy + .45175)))
    k = (np.minimum(x, y) >= 7) & (np.maximum(x, y) <= 28)
    X, Y = X[k], Y[k]
    C = np.zeros((np.ptp(Y) + 1, np.ptp(X) + 1), int)
    np.add.at(C, (Y.max() - Y, X - X.min()), 1)
    level = [0]
    for _ in range(C.max()):
        level.append(((level[-1] + 27) * 256 - level[-1] * 27) >> 8)                                  # 8-bit blending
    return np.array(level, np.uint8)[C], 464.4 + .72 * X.min(), 40.2852 + .72 * Y.min()


WINDOW = 26                 # best-case window of panels 5 and 6 of Fig. 1, identified from the drawn weights and intervals
SOURCE = os.path.join(PREVIOUS, "figs")


def workflow(T, out):
    """Fig. 1: only panels 5, 6 (intervals and fusion weights of one window) and 7 (fused estimate vs. reference, all labelled
    windows) are redrawn, by changing their coordinates, labels and image in the published file; no source of the other panels
    exists. With the R1 predictions the result equals that file."""
    b = open(os.path.join(SOURCE, "workflow.pdf"), "rb").read()
    D, k = T.D, T.D.best[WINDOW]
    ref, one = D.Y["rr"][k], lambda r, m: {q: v[WINDOW] for q, v in D.get(r, m, "best").items()}
    objs = {int(m[1]): m[2] for m in re.finditer(rb"(?ms)^(\d+) 0 obj\n(.*?)\nendobj$", b)}
    stream = lambda o: re.search(rb"(?s)stream\r?\n(.*)\r?\nendstream", o)
    page = next(i for i, o in objs.items() if stream(o) and b"FlateDecode" in o and b"/Subtype" not in o
                and b"305.6724 25.1436 59.2848 59.07 re" in zlib.decompress(stream(o)[1]))
    t = zlib.decompress(stream(objs[page])[1]).decode("latin1")
    N, X = r"-?[\d.]+", lambda v: 305.6724 + (v + 4) * 59.2848 / 9                       # axis: reference -4 ... +5 br/min

    def sub(pattern, new, text):
        text, c = re.subn(pattern, new, text)
        assert c == 1, (c, pattern)
        return text

    for m, y, label in (("mc", "72.052129", "70.4193169118"), ("ens", "54.6786", "53.0457875"), ("der", "37.305071", "35.6722580882")):
        g, q = one("novelda", m), D.qs["novelda", m, "rr", "own"][k]
        e, thin, thick = g["p"] - ref, q * g["u"], 1.96 * g["a"]
        assert -4 < e - max(thin, thick) and e + max(thin, thick) < 3.2, "does not fit into the panel"
        ends = iter([(e - thin, e + thin), (e - thick, e + thick)])
        t, c = re.subn(rf"{N} {re.escape(y)} m\n{N} {re.escape(y)} l", lambda _: "{0:.6f} {2} m\n{1:.6f} {2} l".format(
            *map(X, next(ends)), y), t) if m != "ens" else re.subn(
            rf"(?<=RG /DeviceRGB cs\n)3[23]{N[2:]} {re.escape(y)} m\n3[34]{N[2:]} {re.escape(y)} l",
            lambda _: "{0:.6f} {2} m\n{1:.6f} {2} l".format(*map(X, next(ends)), y), t)
        assert c == 2, (m, c)
        dot = re.search(rf"({N}) {float(y) - 1.5:.6f}".rstrip("0") + r"0* m\n(?:[\d. ]+ c\n)+", t)
        dx = X(e) - float(dot[1])
        move = lambda l: " ".join(f"{float(v) + dx:.6f}" if i % 2 == 0 and v not in "mc" else v for i, v in enumerate(l.split()))
        t = t[:dot.start()] + "\n".join(map(move, dot[0].strip().split("\n"))) + "\n" + t[dot.end():]
        t = sub(rf"(1 0 -0 1 ){N} {re.escape(label)} cm", rf"\g<1>{X(e + thin) + 1.6468:.6f} {label} cm", t)
    w = np.array([one(r, "ens")["u"] for r in ("fmcw", "novelda", "umain")]) ** -2.
    w /= w.sum()
    assert abs(w.round(2).sum() - 1) < 1e-9 and w.max() < .58
    for x0, x1, lx, v in (("385.517587", "397.559813", "385.4137", w[0]), ("404.044087", "416.086313", "403.9402", w[1]),
                          ("422.570587", "434.612813", "422.4667", w[2])):
        top = 37.046045 + 70.01444 * v
        t = sub(rf"{x1} (?!37\.046045){N} l\n{x0} {N} l", f"{x1} {top:.6f} l\n{x0} {top:.6f} l", t)
        t = sub(rf"(1 0 -0 1 {re.escape(lx)} ){N}( cm\nBT\n/F2 7 Tf\n0 0 Td\n\[ \().*?(\) \] TJ)", lambda z: z[1] + f"{top + 2.915913:.6f}"
                + z[2] + "".join("\0" + c for c in f"{v:.2f}") + z[3], t)
    ok = np.isfinite(D.Y["rr"])
    A, x0, y0 = scatter(D.Y["rr"][ok], fused(D)[ok])
    t = sub(r"q 42\.48 0 0 29\.52 464\.4 40\.2852 cm /I4 Do Q",
            f"q {.72 * A.shape[1]:.2f} 0 0 {.72 * A.shape[0]:.2f} {x0:.4f} {y0:.4f} cm /I4 Do Q", t)
    mask = next(i for i, o in objs.items() if b"/ColorSpace /DeviceGray" in o and b"/Width 59 /Height 41" in o)
    assert sum(b"/SMask %d 0 R" % mask in o for o in objs.values()) == 1
    color = next(i for i, o in objs.items() if b"/SMask %d 0 R" % mask in o)
    dim = b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /BitsPerComponent 8 /Filter /FlateDecode " % A.shape[::-1]
    for i, raw, extra in ((mask, A.tobytes(), b"/ColorSpace /DeviceGray"),
                          (color, (A > 0).tobytes(), b"/ColorSpace [/Indexed /DeviceRGB 1 <ffffff4a3aa7>] /SMask %d 0 R" % mask)):
        z = zlib.compress(raw, 9)
        objs[i] = dim + extra + b" /Length %d >>\nstream\n" % len(z) + z + b"\nendstream"
    z = zlib.compress(t.encode("latin1"), 9)
    head = re.sub(rb"/Length \d+( 0 R)?", b"/Length %d" % len(z), objs[page][:stream(objs[page]).start()])
    objs[page] = head + b"stream\n" + z + b"\nendstream"
    res, pos = b[:b.index(b"1 0 obj")], {}
    for i in sorted(objs):
        pos[i] = len(res)
        res += b"%d 0 obj\n" % i + objs[i] + b"\nendobj\n"
    n, start = max(objs) + 1, len(res)
    res += b"xref\n0 %d\n0000000000 65535 f \n" % n + b"".join(
        b"%010d 00000 n \n" % pos[i] if i in pos else b"0000000000 65535 f \n" for i in range(1, n))
    res += b"trailer\n" + re.search(rb"(?s)trailer\n(.*?)\nstartxref", b)[1] + b"\nstartxref\n%d\n%%%%EOF\n" % start
    open(out, "wb").write(res)


FIGS = {"workflow": (workflow, "none"), "dual_heatmap": (dual, "none", "rr"), "fusion_rr": (fusion, "none", "rr"), "coverage_rr": (coverage, "none", "rr"),
        "supp_dual_hr": (dual, "none", "hr"), "supp_cov_hr": (coverage, "none", "hr"), "supp_fusion_hr": (fusion, "none", "hr"),
        "supp_conditions": (conditions, "none"), "sparsification": (sparsification, "none"), "agreement": (agreement, "none"),
        "supp_dual_rr_aug": (dual, "noise", "rr"), "supp_cov_rr_aug": (coverage, "noise", "rr")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", default="r2", choices=("r1", "r2"))
    ap.add_argument("--only", nargs="*", default=list(FIGS))
    ap.add_argument("--cache", default="", help="pickle written by tables.py")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    T = {}
    for k in a.only:
        f, aug, *v = FIGS[k]
        if aug not in T:
            path = a.cache and a.cache + ("" if aug == "none" else "." + aug)
            D = pickle.load(open(path, "rb")) if path and os.path.exists(path) else Data(a.src, aug)
            T[aug] = Tables(D)
        if f is workflow:
            workflow(T[aug], os.path.join(a.out, k + ".pdf"))
            print("written", k, flush=True)
            continue
        fig = f(T[aug], *v)
        fig.savefig(os.path.join(a.out, k + ".pdf"), dpi=400)
        plt.close(fig)
        if k == "agreement":
            finish(os.path.join(a.out, k + ".pdf"))
        print("written", k, flush=True)


if __name__ == "__main__":
    main()
