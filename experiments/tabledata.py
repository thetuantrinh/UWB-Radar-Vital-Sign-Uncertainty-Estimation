"""Loads the saved predictions of one model set into arrays ordered by window, for tables.py and figures.py (CPU).
    D = Data("r2")          the 90 networks of the paper (results/networks/<none|noise>/<radar>_f<k>/pred.npz)
    D = Data("r1")          the predictions of the previous version (runs_dualuq/), used only to test the table code
D.get(radar, method, set, vital) -> dict(p, u, a, e): prediction, uncertainty, aleatoric and epistemic part. Set "test" has
one entry per window (10,089); "<degradation>:<level>" one entry per best-case window (824, order D.best).
D.q, D.thr: conformal factor and alert threshold of each window's fold, from the two validation participants of that fold.
"""
import os

import numpy as np

from common import FOLDS, OUT, RADAR_LIST, ROOT, meta
from metrics import auroc, output, qhat  # noqa: F401

NAMES = {"thermal": "thermal", "quantization": "quantization", "impulsive": "impulsive", "interference": "interference",
         "phase_noise": "phase drift", "iq_imbalance": "IQ imbalance", "gain_drift": "gain drift",
         "frame_loss": "frame loss", "timing_jitter": "timing jitter", "clock_drift": "clock drift",
         "static_clutter": "static clutter", "moving_clutter": "moving clutter", "multipath": "slow-time echo",
         "range_offset": "range offset", "body_motion": "body motion (CM)", "vibration_hr": "vibration (HR)",
         "vibration_rr": "vibration (RR)"}
FAMILY = {"receiver": ("thermal", "quantization", "impulsive", "interference"),
          "oscillator/gain": ("phase_noise", "iq_imbalance", "gain_drift"),
          "timing": ("frame_loss", "timing_jitter", "clock_drift"),
          "scene": ("static_clutter", "moving_clutter", "multipath", "range_offset"),
          "motion": ("body_motion", "vibration_hr", "vibration_rr")}
TITLE = {"novelda": "Novelda", "umain": "UMAIN", "fmcw": "FMCW"}
NETS, METH = ("mc", "ens", "der"), ("mc", "ens", "der", "cls", "mean", "median")


class Data:
    def __init__(self, src="r2", aug="none", vitals=("rr", "hr"), alert="val"):
        """alert: "val" = threshold from the fold's validation participants (labelled clean best case)
                  "other" = clean best-case test windows of the other folds (previous version)"""
        self.src, self.aug = src, aug
        M = self.M = meta()
        self.code, self.is_best, self.rec = M["code"], M["best_case"], M["rec"]
        self.Y = {v: M[v].astype(float) for v in ("rr", "hr")}
        self.best = np.flatnonzero(self.is_best)
        self.people = np.unique(self.code)
        n, pos = len(self.code), np.full(len(self.code), -1)
        pos[self.best] = np.arange(len(self.best))
        self.S, self.q, self.qs, self.thr, self.val, self.raw = {}, {}, {}, {}, {}, {}
        self.fold = np.full(n, -1)
        for r in RADAR_LIST:
            for f in FOLDS:
                R2 = np.load(os.path.join(OUT, aug, f"{r}_f{f}", "pred.npz"), allow_pickle=True)
                Z = R2 if src == "r2" else np.load(os.path.join(ROOT, "runs_dualuq", aug, f"{r}_f{f}.npz"),
                                                   allow_pickle=True)
                Z = {k: Z[k] for k in Z.files if not k.startswith("raw|noise")}
                if src == "r1":
                    assert (Z["idx|test"] == R2["idx|test"]).all() and (Z["idx|val"] == R2["idx|val"]).all()
                    for k in R2.files:                                        # classical part: unchanged, same draws
                        if "|cls|" in k or k.startswith("const|"):
                            Z[k] = R2[k]
                te, be, va = Z["idx|test"], pos[Z["idx|best"]], Z["idx|val"]
                self.fold[te] = f
                sets = ["test"] + sorted({k.split("|")[0] for k in Z if k.startswith("noise:")})
                for v in vitals:
                    for m in METH:
                        if m == "cls" and v == "hr":
                            continue
                        p, u, a, e = output(Z, "val", m, v, len(va))
                        self.val[r, m, v, f] = dict(i=va, p=p, u=u)
                        k = np.isfinite(self.Y[v][va])
                        s_, who = np.abs(p - self.Y[v][va])[k] / u[k], self.code[va][k]
                        one, two = sorted(np.unique(who))
                        q = dict(own=qhat(s_), first=qhat(s_[who == one]), second=qhat(s_[who == two]))
                        for n_, x in q.items():
                            self.qs.setdefault((r, m, v, n_), np.full(n, np.nan))[te] = x
                        self.thr.setdefault((r, m, v), np.full(n, np.nan))[te] = np.quantile(u[k & self.is_best[va]], 0.95)
                        for name in sets:
                            key, i, size = name, (te if name == "test" else be), (n if name == "test" else len(self.best))
                            if f"{key}|{m}|{v}|pred" not in Z and m not in ("mean", "median"):
                                continue
                            tag = name if name == "test" else name[6:]
                            d = self.S.setdefault((r, m, tag, v), {x: np.full(size, np.nan) for x in "puae"})
                            for x, y in zip("puae", output(Z, key, m, v, len(i))):
                                d[x][i] = y
                    for m in NETS:
                        if f"raw|test|{m}|{v}" in Z:
                            self.raw[r, m, v, f] = Z[f"raw|test|{m}|{v}"].astype(float)
                            if v == "rr":
                                self.raw[r, m, "val", f] = Z[f"raw|val|{m}|rr"].astype(float)
        self.levels = {}
        for (r, m, tag, v) in self.S:
            if tag != "test" and r == "novelda" and m == "ens" and v == "rr":
                g, l = tag.split(":")
                self.levels.setdefault(g, []).append(l)
        for g, L in self.levels.items():                                      # mild to severe
            L.sort(key=float, reverse=g in ("thermal", "quantization", "interference"))
        if alert == "other":
            for (r, m, v), t in self.thr.items():
                u, k = self.S[r, m, "test", v]["u"], self.is_best
                for f in FOLDS:
                    t[self.fold == f] = np.quantile(u[k & (self.fold != f)], 0.95)

    def get(self, r, m, s, v="rr"):
        """s: "test", "best" (clean best case) or "<degradation>:<level>"."""
        d = self.S[r, m, "test" if s == "best" else s, v]
        return {k: x[self.best] for k, x in d.items()} if s == "best" else d

    def idx(self, s):
        return np.arange(len(self.code)) if s == "test" else self.best

    def severe(self, g):
        return f"{g}:{self.levels[g][-1]}"

    def lab(self, r, m, s, v="rr"):
        """Labelled windows only, with y, |error|, participant, conformal half-width and threshold."""
        i, d = self.idx(s), self.get(r, m, s, v)
        k = np.isfinite(self.Y[v][i])
        i = i[k]
        o = {x: y[k] for x, y in d.items()}
        o.update(i=i, y=self.Y[v][i], who=self.code[i], q=self.qs[r, m, v, "own"][i], thr=self.thr[r, m, v][i])
        o["err"] = np.abs(o["p"] - o["y"])
        o["h"] = o["q"] * o["u"]
        return o


class Boot:
    """Participant bootstrap: the same 2,000 draws of 17 participants for every quantity."""
    def __init__(self, people, n=2000, seed=0):
        self.people = people
        B = np.random.default_rng(seed).integers(0, len(people), (n, len(people)))
        self.W = np.stack([(B == i).sum(1) for i in range(len(people))], 1).astype(float)       # draws x participants

    def sums(self, x, who):
        return np.array([[x[who == c].sum(), (who == c).sum()] for c in self.people], float)

    def mean(self, x, who):
        """mean and 95 % interval of a per-window quantity"""
        b = self.W @ self.sums(x, who)
        return (x.mean(), *np.nanpercentile(b[:, 0] / b[:, 1], [2.5, 97.5]))

    def ratio(self, x, y, who):
        """100 (1 - mean x / mean y)"""
        b = self.W @ np.c_[self.sums(x, who)[:, 0], self.sums(y, who)[:, 0]]
        return (100 * (1 - x.sum() / y.sum()), *np.percentile(100 * (1 - b[:, 0] / b[:, 1]), [2.5, 97.5]))

    def auroc(self, pos, neg, who):
        """Participant matrix of wins, so that a draw is a quadratic form. pos, neg: same windows, same order."""
        P, N = [pos[who == c] for c in self.people], [np.sort(neg[who == c]) for c in self.people]
        A = np.array([[(np.searchsorted(b, a, "left") + np.searchsorted(b, a, "right")).sum() / 2 for b in N] for a in P])
        c = np.array([len(x) for x in P], float)
        n = self.W @ c
        return A.sum() / c.sum() ** 2, np.einsum("bi,ij,bj->b", self.W, A, self.W) / n ** 2


def intervals(d, alpha=0.05):
    """coverage, mean width, interval (Winkler) score of labelled windows"""
    return (d["err"] <= d["h"]).mean(), 2 * d["h"].mean(), (2 * d["h"] + 2 / alpha * np.maximum(d["err"] - d["h"], 0)).mean()


def keep_mae(u, err, share):
    return err[np.argsort(u, kind="stable")[:round(share * len(err))]].mean()
