"""Classical RR error under further noise draws (supplement: rev_seeds, rev_bodyonly, r5_paired bottom, r4_native bottom), CPU.
    python experiments/classical_draws.py --run novelda --set seeds      # also umain, fmcw; sets: seeds paired body clutter
    python experiments/classical_draws.py --run fmcw --set drift --out DIR   # drift of a static reflector (caption of r4_native)
    python experiments/classical_draws.py --table --out DIR              # the tables and classical_draws.json
Every setting (about 3 s) is stored as one file of window errors in $R2_CACHE/draws, so an interrupted run continues where it
stopped; run at most one process per CPU core. Draw 0 is the survey: seed crc32("name|level|fold"). Further draws append a tag to
that text (TAGS below): s1, s2 give the published rev_seeds. The seeds of the published r5_paired (draws 1-5) and r4_native (bottom)
could not be recovered (more than 20 and 80 forms tried); here d1-d5 are used, and the clutter test starts from the seeds of the survey.
Rewritten on 25 Dec 2026; the original script is lost.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from classical_tables import NAME, TITLE, Survey, num, tabular
from common import CACHE, RADAR_LIST, ROOT, seed_of
from radarnoise.constants import FS_OUT, RADARS
from radarnoise.demod import _centre, demodulate
from radarnoise.estimators import RR_BAND, band_peak, bp_weight, spectrum
from radarnoise.noise import NOISES, apply
from radarnoise.noise_v2 import body_motion_body, cm_reference
from tabledata import Boot

LEVELS = {**{k: v["levels"] for k, v in NOISES.items()}, "body_motion_body": NOISES["body_motion"]["levels"]}
SEEDS = ["thermal", "impulsive", "interference", "phase_noise", "gain_drift", "moving_clutter", "range_offset", "body_motion",
         "body_motion_body", "vibration_rr"]
PAIRED = [("phase_noise", (.1, .3, 1.0)), ("gain_drift", (.1, .2, .5)), ("vibration_rr", (.3, 1, 3)), ("body_motion", (1, 2, 5)),
          ("interference", (0, -10)), ("thermal", (0, -10))]
TAGS = {"seeds": ("s1", "s2"), "paired": ("d1", "d2", "d3", "d4", "d5")}
CLUTTER = [("gain_drift", .1, "gain drift 0.1"), ("gain_drift", .2, "gain drift 0.2"),
           ("phase_noise", .1, r"phase drift 0.1\,rad/$\sqrt{\mathrm s}$"), ("phase_noise", .3, r"phase drift 0.3\,rad/$\sqrt{\mathrm s}$")]
NAMES = {**NAME, "body_motion_body": "body motion (body)"}
name_of = lambda g: NAMES.get(g, g.replace("_", " "))


def jobs(kind, radar):
    """(degradation, level, tag, static clutter in dB or None, static-reflector reference)"""
    if kind == "seeds":
        J = [(g, l, t, None, False) for g in SEEDS for l in LEVELS[g] for t in TAGS["seeds"]]
        return J + [("body_motion_body", l, "", None, False) for l in LEVELS["body_motion_body"]]
    if kind == "paired":
        return [(g, l, t, None, False) for g, L in PAIRED for l in L for t in TAGS["paired"]] if radar != "fmcw" else []
    if kind == "body":
        return [("clean", 0, "", None, True)] + [(g, l, "", None, r) for g in ("body_motion", "body_motion_body", "vibration_rr")
                                                 for l in LEVELS[g] for r in (False, True)]
    if kind == "clutter":
        return [(g, l, t, c, False) for t in ("", *TAGS["paired"]) for g, l, _ in CLUTTER for c in (10, 20, 30)] if radar != "fmcw" else []


STORE = os.path.join(ROOT, "results", "networks", "summary", "classical_draws.npz")       # all window errors, written by --pack


def path(radar, job):
    return os.path.join(CACHE, "draws", radar + "_" + "_".join(str(x) for x in job) + ".npy")


class Radar:
    def __init__(self, radar):
        Z = np.load(f"{ROOT}/data/{radar}_w40_s2_best.npz", allow_pickle=True)
        self.radar, self.z, self.y, self.fold = radar, torch.as_tensor(Z["iq"]), Z["rr"].astype(float), Z["fold"]
        self.k0, self.ok = torch.as_tensor(Z["chest_k"].astype(np.int64)), np.isfinite(self.y)

    def error(self, g, level, tag, clutter, ref):
        """absolute error of the labelled windows, in file order"""
        R, e = RADARS[self.radar], np.full(len(self.y), np.nan)
        for f in range(5):
            j = np.flatnonzero(self.fold == f)
            z, c = self.z[j], dict(k0=self.k0[j], lam=R["wavelength_m"], fs=FS_OUT)
            gen = torch.Generator().manual_seed(seed_of(g, level, f, *([tag] if tag else [])))
            if clutter is not None:                       # the level of the clutter only; its random phase has its own seed
                z = apply("static_clutter", z, clutter, torch.Generator().manual_seed(
                    seed_of("static_clutter", clutter, f, *([tag] if tag else []))), c)
            if g == "body_motion_body":
                fm = self.radar == "fmcw"
                z = body_motion_body(z, level, gen, dict(c, bin_m=R["bin_m"], migrate=not fm, body_bins=1 if fm else None))
            elif g != "clean":
                z = apply(g, z, level, gen, c)
            if ref:
                z = cm_reference(z, c["k0"])
            o = self.ok[j]
            d = torch.nan_to_num(demodulate(self.radar, z[o]).float(), 0.0)
            S, fr = spectrum(d, FS_OUT)
            pk, snr = band_peak(S * bp_weight(fr, *RR_BAND), fr, *RR_BAND)
            e[j[o]] = np.abs(60 * pk[torch.arange(len(d)), snr.argmax(-1)].numpy() - self.y[j[o]])
        return e[self.ok]


def run(a):
    torch.set_num_threads(1)
    os.makedirs(os.path.join(CACHE, "draws"), exist_ok=True)
    todo = [j for j in jobs(a.set, a.run)[a.part[0]::a.part[1]] if not os.path.exists(path(a.run, j))]      # split first: fixed shares
    R, t0 = Radar(a.run) if todo else None, time.time()
    for i, j in enumerate(todo):
        e = R.error(*j)
        np.save(path(a.run, j) + ".part.npy", e)
        os.replace(path(a.run, j) + ".part.npy", path(a.run, j))
    print(a.run, a.set, len(todo), "settings in", round(time.time() - t0), "s", flush=True)


def drift():
    """FMCW, all windows: drift of the bin with the strongest mean return at least three bins from the chest. Phase: SD of the
    unwrapped phase change over a lag, divided by sqrt(lag) (rad/sqrt(s)); gain: SD of |z| / mean |z| in 0.01-0.3 Hz.
    The lag was not documented. 10 s gives the published 0.94; shorter lags give more (1 s: 1.33), as noise adds to each change."""
    Z = np.load(f"{ROOT}/data/fmcw_w40_s2.npz", allow_pickle=True)
    iq, k0, o = Z["iq"], Z["chest_k"].astype(int), {}
    f = np.fft.rfftfreq(iq.shape[-1], 1 / FS_OUT)
    for s in range(0, len(iq), 1024):
        z = iq[s:s + 1024]
        far = np.abs(np.arange(z.shape[1])[None] - k0[s:s + 1024, None]) >= 3
        x = z[np.arange(len(z)), np.where(far, np.abs(z.mean(-1)), -1).argmax(1)]
        p, a = np.unwrap(np.angle(x)), np.abs(x) / np.abs(x).mean(-1, keepdims=True)
        for lag in (1, 2, 5, 10):
            k = int(lag * FS_OUT)
            o.setdefault(f"phase_{lag}s", []).append((p[:, k:] - p[:, :-k]).std(-1) / np.sqrt(lag))
        G = np.fft.rfft(a - 1) * ((f >= .01) & (f <= .3))
        o.setdefault("gain", []).append(np.sqrt(2 * (np.abs(G) ** 2).sum(-1)) / z.shape[-1])
    o = {k: float(np.median(np.concatenate(v))) for k, v in o.items()}
    # the SD is taken around the window's own mean change, so it is too low for long lags: the same estimate for a random walk of 1 rad/sqrt(s)
    w = np.cumsum(np.random.default_rng(0).standard_normal((4000, iq.shape[-1])) / FS_OUT ** .5, 1)
    for lag in (1, 2, 5, 10):
        k = int(lag * FS_OUT)
        o[f"random_walk_{lag}s"] = float(np.median((w[:, k:] - w[:, :-k]).std(-1)) / np.sqrt(lag))
        o[f"corrected_{lag}s"] = o[f"phase_{lag}s"] / o[f"random_walk_{lag}s"]
    print("FMCW static reflector, medians over", len(iq), "windows:", {k: round(v, 3) for k, v in o.items()})
    return o


class Errors:
    """window errors in the order of the data file; draw 0 of the survey comes from the survey file"""
    def __init__(self):
        self.S = {r: Survey(r) for r in RADAR_LIST}
        self.o = {r: np.argsort(s.index) for r, s in self.S.items()}
        self.store = np.load(STORE) if os.path.exists(STORE) else {}

    def __call__(self, r, g, l, tag="", clutter=None, ref=False):
        s, c = self.S[r], f"{g}|{l}"
        if not tag and clutter is None and not ref and c in s.cfg:
            e = s.err("rr_fft_snr", c)[self.o[r]]
            return e[np.isfinite(e)]
        p = path(r, (g, l, tag, clutter, ref))
        return np.load(p) if os.path.exists(p) else self.store[os.path.basename(p)[:-4]]

    def const(self, r):
        e = self.S[r].err("rr_constant")[self.o[r]]
        return e[np.isfinite(e)], self.S[r].who[self.o[r]][np.isfinite(e)]


def seeds(E, J):
    L = []
    for r in RADAR_LIST:
        for i, g in enumerate(SEEDS):
            c = []
            for l in LEVELS[g]:
                m = [E(r, g, l, t).mean() for t in ("", *TAGS["seeds"])]
                J[f"{r}|{g}|{l}"] = m
                c.append(f"{m[0]:.2f} ({min(m):.2f}--{max(m):.2f})")
            L.append(f"{TITLE[r] if i == 0 else ''} & {name_of(g)} & " + " & ".join(c + [""] * (6 - len(c)))
                     + r" \\" + (r" \midrule" if g == SEEDS[-1] and r != RADAR_LIST[-1] else ""))
    cap = ("Classical RR MAE (br/min, best case) at each level (mild $\\rightarrow$ severe) for seed 0, which is the\n"
           "realization of the survey of Tables~\\ref{tab:surveynoveldarr}--\\ref{tab:surveyfmcwhr}, with the minimum--maximum over three "
           "independent degradation seeds in\nparentheses.")
    return tabular("table*", cap, "tab:seeds", "scriptsize", 2, "@{}llcccccc@{}",
                   "Radar & Degradation & \\multicolumn{6}{c}{level} \\\\ \\midrule\n" + "\n".join(L))


def body(E, J):
    L = []
    for r in RADAR_LIST:
        f = lambda g, l: (lambda m: f"{m[0]:.2f} / {m[1]:.2f}")(J.setdefault(f"{r}|{g}|{l}", [E(r, g, l).mean(), E(r, g, l, ref=True).mean()]))
        for i, g in enumerate(("body_motion", "body_motion_body", "vibration_rr")):
            c = [f(g, l) for l in LEVELS[g]]
            L.append(f"{TITLE[r] if i == 0 else ''} & {name_of(g)} & " + " & ".join(c + ["--"] * (5 - len(c))) + r" \\")
        L.append(" & clean & \\multicolumn{5}{l}{" + f("clean", 0) + r"} \\" + (r" \midrule" if r != RADAR_LIST[-1] else ""))
    cap = ("Classical RR MAE (br/min, best case) under common-mode (CM) and body-only motion and breathing-band\n"
           "mount vibration, without / with the static-reflector phase reference, at each level (body motion 0.2, 0.5, 1, 2,\n"
           "5\\,mm; vibration 0.1, 0.3, 1, 3\\,mm).")
    return tabular("table*", cap, "tab:bodyonly", "footnotesize", 4, "@{}llccccc@{}",
                   "Radar & Degradation & \\multicolumn{5}{c}{level 1 $\\rightarrow$ 5: without / with reference} \\\\ \\midrule\n" + "\n".join(L))


def paired(E, J, boot):
    """lower part of r5_paired"""
    L = []
    for g, levels in PAIRED:
        for i, l in enumerate(levels):
            c = []
            for r in ("novelda", "umain"):
                k, who = E.const(r)
                D = [E(r, g, l, t) for t in ("", *TAGS["paired"])]
                b, m = [boot.mean(d - k, who) for d in D], [d.mean() for d in D]
                J[f"{r}|{g}|{l}"] = dict(mae=m, ci=b)
                c += [f"{m[0]:.2f}", f"{min(m):.2f}--{max(m):.2f}", f"{b[0][0]:+.2f} [{b[0][1]:+.2f}, {b[0][2]:+.2f}]",
                      f"{sum(x > k.mean() for x in m)}/{len(D)}", f"{sum(x[1] > 0 for x in b)}/{len(D)}"]
            L.append(f"{name_of(g) if i == 0 else ''} & {l} & " + " & ".join(c) + r" \\")
    return "\n".join(L) + "\n"


def clutter(E, J):
    """lower part of r4_native"""
    L = []
    for r in ("novelda", "umain"):
        m = [E(r, "clean", 0).mean()] + [E(r, "static_clutter", c).mean() for c in (10, 20, 30)]
        J[f"{r}|clutter"] = m
        L.append(f"{TITLE[r]} & static clutter only & " + " & ".join(f"{x:.2f}" for x in m) + r" \\")
        for g, l, t in CLUTTER:
            D = [[E(r, g, l, x, c).mean() for c in (None, 10, 20, 30)] for x in ("", *TAGS["paired"])]        # first: seeds of the survey
            J[f"{r}|{g}|{l}"], m = D, D[0]
            L.append(f" & + {t} & " + " & ".join(f"{x:.2f}" for x in m) + r" \\")
        L[-1] += r" \midrule" if r == "novelda" else ""
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=RADAR_LIST)
    ap.add_argument("--set", choices=["seeds", "paired", "body", "clutter", "drift"])
    ap.add_argument("--part", nargs=2, type=int, default=(0, 1), help="i n: every n-th setting, starting at i")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--pack", action="store_true", help="collect $R2_CACHE/draws in results/networks/summary/classical_draws.npz")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.pack:
        F = sorted(f for f in os.listdir(os.path.join(CACHE, "draws")) if f.endswith(".npy"))
        np.savez_compressed(STORE, **{f[:-4]: np.load(os.path.join(CACHE, "draws", f)) for f in F})
        return print(len(F), "settings stored in", STORE)
    if a.run:
        if a.set != "drift":
            return run(a)
        os.makedirs(a.out, exist_ok=True)
        return json.dump(drift(), open(os.path.join(a.out, "drift_fmcw.json"), "w"), indent=1)
    os.makedirs(a.out, exist_ok=True)
    E, J = Errors(), {k: {} for k in ("seeds", "body", "paired", "clutter")}
    T = dict(rev_seeds=seeds(E, J["seeds"]), rev_bodyonly=body(E, J["body"]), r4_native_bottom=clutter(E, J["clutter"]),
             r5_paired_bottom=paired(E, J["paired"], Boot(np.unique(E.S["novelda"].who))))
    for k, t in T.items():
        open(os.path.join(a.out, k + ".tex"), "w").write(t)
    json.dump(J, open(os.path.join(a.out, "classical_draws.json"), "w"), indent=1, default=float)
    print("written:", *T)


if __name__ == "__main__":
    main()
