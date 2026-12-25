"""Every table of the paper and the supplement that depends on the networks, from the saved predictions (CPU, about 1 min).
Tables of the classical estimators alone, of the reference and of the heart-rate chain are unchanged and not rebuilt.
    python experiments/tables.py --out DIR [--src r2|r1] [--only NAME ...] [--cache FILE]
--src r1 rebuilds the tables of the previous version from its predictions, as a test of this code (check_tables.py).
Rules (conformal factor, alert and SQI thresholds) come from the two validation participants of each fold.
"""
import argparse
import json
import os
import pickle
import re

import numpy as np
from scipy.stats import spearmanr
from scipy.stats import t as student

from common import PREVIOUS
from exact_intervals import mixture_quantile
from tabledata import (FAMILY, FOLDS, NAMES, NETS, OUT, RADAR_LIST, ROOT, TITLE, Boot, Data, auroc, intervals, keep_mae, qhat)

R1 = os.path.join(PREVIOUS, "supp_tables")                    # unchanged rows and captions are taken from here
DRAWS = os.path.join(ROOT, "results", "rebuilt", "classical")                  # output of classical_draws.py


def mark(old, new):
    """new table rows with the cells that differ from the old ones in \\rev{}; the part before a changed interval stays black"""
    out = []
    for a, b in zip(old, new, strict=True):
        A, B = (re.split(r"(?<!\\)&", x.rstrip().removesuffix(r"\\")) for x in (a, b))
        for i, (x, y) in enumerate(zip(A, B, strict=True)):
            if x.strip() != y.strip():
                k = y.find("[") if "[" in y and x.split("[")[0].strip() == y.split("[")[0].strip() else 0
                v = y[k:].strip()
                B[i] = (y[:k] or " ") + "\\rev{" + v + "} "
            else:
                B[i] = x
        out.append("&".join(B).rstrip() + r" \\")
    return out
LABEL = {"mc": "MC dropout", "ens": "Ensemble", "der": "Evidential", "cls": "Classical + SQI",
         "mean": "training mean", "median": "training median"}
HARM = ("thermal", "impulsive", "interference", "phase_noise", "gain_drift", "moving_clutter", "range_offset",
        "body_motion", "vibration_rr")


def n(x, d=2):
    if x is None or not np.isfinite(x):
        return "--"
    s = f"{x:.{d}f}"
    return s.replace("-", "$-$")


def sg(x, d=2):
    return f"{x:+.{d}f}".replace("-", "$-$")


def ci(t, d=2, f=n):
    return f"{f(t[0], d)} [{f(t[1], d)}, {f(t[2], d)}]"


def table(env, caption, label, size, sep, cols, head, rows, pre="", post=""):
    """rows: list of cell lists or raw strings (rules)."""
    body = "\n".join(r if isinstance(r, str) else " & ".join(map(str, r)) + r" \\" for r in rows)
    return (f"\\begin{{{env}}}[!htb]\n\\caption{{{caption}}}\\label{{{label}}}\n{pre}\\centering\\{size}\n"
            f"\\setlength{{\\tabcolsep}}{{{sep}pt}}\n{{\\revcolor\\begin{{tabular}}{{{cols}}}\n\\toprule\n{head}\n{body}\n"
            f"\\bottomrule\n\\end{{tabular}}}}{post}\n\\end{{{env}}}\n")


MID = r"\midrule"


class Tables:
    def __init__(self, D, plain=None):
        """plain: Tables of the clean-trained networks, for the comparison with the noise-augmented ones"""
        self.D, self.B, self.plain = D, Boot(D.people), plain
        self.L = {}

    def lab(self, *k):
        if k not in self.L:
            self.L[k] = self.D.lab(*k)
        return self.L[k]

    def ause(self, d):
        """area between the sparsification curve and its oracle (0-90 % rejected), divided by the MAE"""
        e, T = d["err"], np.arange(0, 1, .1)
        a, b = e[np.argsort(d["u"], kind="stable")], np.sort(e)
        c = [round(len(e) * (1 - t)) for t in T]
        return np.trapezoid([a[:k].mean() - b[:k].mean() for k in c], T) / e.mean()

    # ------------------------------------------------------------------------------------------------ main paper
    def uq(self, constants=True):
        rows, best = [], {}
        for r in RADAR_LIST:
            block = []
            for m in ("mc", "ens", "der", "cls"):
                d = self.lab(r, m, "test", "rr")
                c, w, s = intervals(d)
                v = [d["err"].mean(), (d["err"] <= 1.96 * d["u"]).mean() if m != "cls" else np.nan, c, w, s,
                     spearmanr(d["u"], d["err"])[0], self.ause(d), keep_mae(d["u"], d["err"], .8)]
                h = []
                if m != "cls":
                    d = self.lab(r, m, "test", "hr")
                    c, w, _ = intervals(d)
                    h = [n(d["err"].mean()), n(c), n(w, 1), n(spearmanr(d["u"], d["err"])[0])]
                block.append((m, v, h))
            V = np.array([b[1] for b in block])
            top = {j: (np.argmax if j == 5 else np.argmin)(np.round(V[:, j], 1 if j in (3, 4) else 2)) for j in (0, 3, 4, 5, 6, 7)}
            for i, (m, v, h) in enumerate(block):
                cells = [n(x, 1 if j in (3, 4) else 2) for j, x in enumerate(v)]
                cells = [f"\\textbf{{{c}}}" if top.get(j) == i else c for j, c in enumerate(cells)]
                rows.append([f"\\multirow{{4}}{{*}}{{{TITLE[r]}}}" if i == 0 else "", LABEL[m], *cells,
                             *(h or [r"\multicolumn{4}{c}{--}"])])
            rows[-1] = " & ".join(rows[-1]) + r" \\ \midrule"
        for i, m in enumerate(("mean", "median")):
            d, h = self.lab("novelda", m, "test", "rr"), self.lab("novelda", m, "test", "hr")
            (c, w, s), (ch, wh, _) = intervals(d), intervals(h)
            rows.append([r"\multirow{2}{*}{Constant}" if i == 0 else "", LABEL[m].capitalize(), n(d["err"].mean()), "--",
                         n(c), n(w, 1), n(s, 1), "--", "--", "--", n(h["err"].mean()), n(ch), n(wh, 1), "--"])
        cap = (r"UQ on clean data (17 unseen subjects, all conditions\rev{; same windows and calibration participants in all "
               r"rows}). \rev{RR: agreement with the concordant depth-camera and PPG reference, available for 53\,\% of windows "
               r"(best case 65\,\%).} PICP: coverage of the 95\,\% interval; MPIW: conformal width; \rev{IS: interval "
               r"score}; $\rho$: Spearman of $\stot$ (classical: $1/\mathrm{SNR}$) with $|e|$; bold: best \rev{per radar}.")
        head = (r" & & \multicolumn{8}{c|}{RR (br/min)} & \multicolumn{4}{c}{HR (bpm)} \\" "\n"
                r"Radar & Method & MAE & PICP raw & PICP conf. & MPIW & IS & $\rho$ & AUSE & MAE@80 & MAE & PICP conf. & MPIW "
                r"& $\rho$ \\ \midrule")
        return table("table*", cap, "tab:uq", "scriptsize", 4, "@{}llcccccccc|cccc@{}", head, rows).replace("[!htb]", "[t]")

    def uqaug(self):
        """same columns as Table V, networks only (self.D holds the noise-augmented runs)"""
        rows = []
        for r in RADAR_LIST:
            for i, m in enumerate(("mc", "ens", "der")):
                d, h = self.lab(r, m, "test", "rr"), self.lab(r, m, "test", "hr")
                (c, w, s), (ch, wh, _) = intervals(d), intervals(h)
                rows.append([f"\\multirow{{3}}{{*}}{{{TITLE[r]}}}" if i == 0 else "", LABEL[m], n(d["err"].mean()),
                             n((d["err"] <= 1.96 * d["u"]).mean()), n(c), n(w, 1), n(s, 1), n(spearmanr(d["u"], d["err"])[0]),
                             n(self.ause(d)), n(keep_mae(d["u"], d["err"], .8)), n(h["err"].mean()), n(ch), n(wh, 1),
                             n(spearmanr(h["u"], h["err"])[0])])
            rows.append(MID)
        cap = (r"UQ on clean data with noise-augmented training (same protocol\rev{, windows} and columns as Table~\ref{M-tab:uq} "
               r"of the main paper).")
        head = (r" & & \multicolumn{8}{c|}{RR (br/min)} & \multicolumn{4}{c}{HR (bpm)} \\" "\n"
                r"Radar & Method & MAE & PICP raw & PICP conf. & MPIW & IS & $\rho$ & AUSE & MAE@80 & MAE & PICP conf. & MPIW "
                r"& $\rho$ \\ \midrule")
        return table("table*", cap, "tab:uqaug", "footnotesize", 4, "@{}llcccccccc|cccc@{}", head, rows[:-1])

    def delta(self, r, g):
        """increase of the ensemble RR MAE at the most severe level of g, labelled best-case windows"""
        return self.lab(r, "ens", self.D.severe(g), "rr")["err"].mean() - self.lab(r, "ens", "best", "rr")["err"].mean()

    def augdelta(self):
        rows = [[name, *(sg(T.delta(r, g), 1) for r in RADAR_LIST for T in (self.plain, self))] for g, name in NAMES.items()]
        cap = (r"RR $\Delta$MAE (br/min) at the most severe level of each degradation, deep ensemble trained on clean windows "
               r"(clean) and with noise augmentation (aug.)\rev{; best-case windows with a reference, identical noise "
               r"realizations}. Range offset was not part of the augmentation.")
        head = (r" & \multicolumn{2}{c}{Novelda} & \multicolumn{2}{c}{UMAIN} & \multicolumn{2}{c}{FMCW} \\" "\n"
                r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}" "\n"
                r"Degradation & clean & aug. & clean & aug. & clean & aug. \\ \midrule")
        return table("table", cap, "tab:augdelta", "footnotesize", 4, "@{}lcccccc@{}", head, rows)

    def participants(self, d):
        P = [intervals({k: x[d["who"] == c] for k, x in d.items()}) for c in np.unique(d["who"])]
        c, w = np.array([p[0] for p in P]), np.array([p[1] for p in P])
        return c, w

    def single(self, r, m, who):
        d = dict(self.lab(r, m, "test"))
        d["h"] = d["u"] * self.D.qs[r, m, "rr", who][d["i"]]
        return intervals(d)[0]

    def exact(self, r, m, half=False):
        """exact raw 95 % intervals on labelled test windows: coverage, width, half-width / sigma, asymmetry"""
        out = []
        for f in FOLDS:
            t = np.flatnonzero(self.D.fold == f)
            y = self.D.Y["rr"][t]
            k, raw = np.isfinite(y), self.D.raw[r, m, "rr", f]
            lo, hi = self.quant(raw, m)
            d = self.D.get(r, m, "test")
            out.append(np.array([(y >= lo) & (y <= hi), hi - lo, (hi - lo) / 2 / d["u"][t],
                                 np.abs(hi + lo - 2 * d["p"][t]) / (hi - lo), t])[:, k])
        return np.concatenate(out, 1)

    @staticmethod
    def quant(raw, m):
        if m == "der":
            g, nu, al, be = raw
            h = student.ppf(0.975, 2 * al) * np.sqrt(be * (1 + nu) / (nu * al))
            return g - h, g + h
        return mixture_quantile(*raw, 0.025), mixture_quantile(*raw, 0.975)

    def calib(self):
        rows = []
        for r in RADAR_LIST:
            d = self.lab(r, "ens", "test")
            c, w = self.participants(d)
            raw = (d["err"] <= 1.96 * d["u"]).mean()
            ex = self.exact(r, "ens")[0].mean() if (r, "ens", "rr", 0) in self.D.raw else np.nan
            rows.append([TITLE[r], n(intervals(d)[0]), f"{n(c.mean())}$\\pm${n(c.std(ddof=1))}", n(c.min()), (c < .9).sum(),
                         f"{n(intervals(d)[1], 1)} ({n(w.min(), 1)}--{n(w.max(), 1)})",
                         f"{n(self.single(r, 'ens', 'first'))}/{n(self.single(r, 'ens', 'second'))}", f"{n(raw)}/{n(ex)}"])
        cap = (r"Conformal RR coverage of the deep ensemble (all conditions\rev{; concordant reference, 53\,\% of windows}). "
               r"Participant: mean $\pm$ SD over 17 participants; MPIW: mean (range over participants), br/min; single: "
               r"first/second validation participant only; raw: Gaussian/\rev{exact}. All methods: Table~\ref{S-tab:coverage}.")
        head = r"Radar & window & participant & min & $<$.90 & MPIW (range) & single & raw \\ \midrule"
        return table("table", cap, "tab:calib", "scriptsize", 2, "@{}lccccccc@{}", head, rows).replace("[!htb]", "[t]")

    def err_row(self, r, g):
        """ensemble / classical: MAE, share |e|>2, AUROC corruption, AUROC error, kept, MAE kept, share kept, no output, MAE@80"""
        out = []
        for m in ("ens", "cls"):
            c, full_c = self.lab(r, m, "best"), self.D.get(r, m, "best")
            s = "best" if g == "clean" else self.D.severe(g)
            d, full = self.lab(r, m, s), self.D.get(r, m, s)
            U, E = (d["u"], d["err"]) if g == "clean" else (np.r_[d["u"], c["u"]], np.r_[d["err"], c["err"]])
            k = d["u"] <= d["thr"]
            thr = self.D.thr[r, m, "rr"][self.D.best]
            rec, ref = self.D.rec[self.D.best], np.isfinite(self.D.Y["rr"][self.D.best])
            hit = np.isin(np.unique(rec[ref]), rec[ref & (full["u"] <= thr)])      # recordings with a labelled window
            out.append([d["err"].mean(), 100 * (d["err"] > 2).mean(), np.nan if g == "clean" else auroc(full["u"], full_c["u"]),
                        auroc(U[E > 2], U[E <= 2]), 100 * k.mean(), d["err"][k].mean() if k.any() else np.nan,
                        100 * (d["err"][k] > 2).mean() if k.any() else np.nan, 100 * (1 - hit.mean()),
                        keep_mae(d["u"], d["err"], .8)])
        return np.array(out)

    def errdet(self):
        lev = {"clean": "clean", "thermal": r"thermal $-10$\,dB", "interference": "interference", "phase_noise": "phase drift 1",
               "gain_drift": "gain drift 0.5", "vibration_rr": r"vibration 3\,mm"}
        rows = []
        for r in ("novelda", "umain"):
            for i, (g, name) in enumerate(lev.items()):
                a, b = self.err_row(r, g)
                f = lambda j, d=2: "--" if np.isnan(a[j]) else f"{n(a[j], d)}/{n(b[j], d)}"
                rows.append([TITLE[r] if i == 0 else "", name, f(0), f(2), f(3), f(4, 0), f(5), f(8)])
            if r == "novelda":
                rows.append(MID)
        cap = (r"Corruption vs.\ error detection (RR, best case, most severe level\rev{; concordant reference, 65\,\% of windows}), "
               r"ensemble $\stot$ / classical SQI: AUROC for degraded vs.\ clean windows (corr.) and for $|e|>2$\,br/min (err.); "
               r"output kept and its MAE at \rev{the validation threshold for} 5\,\% clean alerts\rev{; @80: MAE of the 80\,\% "
               r"most certain windows}. Full: Table~\ref{S-tab:errdetfull}.")
        head = r"Radar & Degradation & MAE & corr. & err. & kept (\%) & MAE kept & \rev{@80} \\ \midrule"
        return table("table", cap, "tab:errdet", "scriptsize", 1.6, "@{}llcccccc@{}", head, rows).replace("[!htb]", "[t]")

    # ------------------------------------------------------------------------------------------------ supplement
    def auroc_main(self):
        rows = []
        for g, name in NAMES.items():
            row, s = [name], self.D.severe(g)
            for r in RADAR_LIST:
                e, c = self.D.get(r, "ens", s), self.D.get(r, "ens", "best")
                q, qc = self.D.get(r, "cls", s), self.D.get(r, "cls", "best")
                A = [auroc(e["a"], c["a"]), auroc(e["e"], c["e"]), auroc(q["u"], qc["u"])]
                b = int(np.argmax(np.round(A, 4)))
                row += [sg(self.lab(r, m, s)["err"].mean() - self.lab(r, m, "best")["err"].mean(), 1) for m in ("ens", "cls")]
                row += [f"\\textbf{{{n(x)}}}" if j == b and round(x, 2) >= .7 else n(x) for j, x in enumerate(A)]
            rows.append(row)
        cap = (r"RR under each degradation at its most severe level (best-case windows): error increase $\Delta$MAE (br/min) of "
               r"the deep ensemble (ens.) and the classical FFT estimator (cls.), and detection AUROC of the ensemble's $\sale$ "
               r"and $\sepi$ and of the classical SQI ($1/\mathrm{SNR}$). 0.5 = chance, $<$0.5 = inverted; bold: best detector if "
               r"$\ge$0.70. $\stot$ and CIs: Table~\ref{tab:aurocfull}; paired differences: Table~\ref{tab:aurocdiff}. CM: "
               r"common-mode.")
        g2 = r"\multicolumn{2}{c}{$\Delta$MAE} & \multicolumn{3}{c%s}{AUROC}"
        head = (r" & \multicolumn{5}{c|}{Novelda} & \multicolumn{5}{c|}{UMAIN} & \multicolumn{5}{c}{FMCW} \\" "\n & "
                + " & ".join(g2 % x for x in ("|", "|", "")) + "\\\\\nDegradation"
                + r" & ens. & cls. & $\sale$ & $\sepi$ & SQI" * 3 + r" \\ \midrule")
        return table("table*", cap, "tab:auroc", "footnotesize", 2.4, "@{}l|ccccc|ccccc|ccccc@{}", head, rows)

    def boots(self):
        if not hasattr(self, "_b"):
            self._b, who = {}, self.D.code[self.D.best]
            for g in NAMES:
                for r in RADAR_LIST:
                    e, c = self.D.get(r, "ens", self.D.severe(g)), self.D.get(r, "ens", "best")
                    q, qc = self.D.get(r, "cls", self.D.severe(g)), self.D.get(r, "cls", "best")
                    self._b[g, r] = {k: self.B.auroc(x, y, who) for k, x, y in (
                        ("ale", e["a"], c["a"]), ("epi", e["e"], c["e"]), ("tot", e["u"], c["u"]), ("sqi", q["u"], qc["u"]))}
        return self._b

    def auroc_full(self):
        rows, p = [], lambda t: (t[0], *np.percentile(t[1], [2.5, 97.5]))
        for g, name in NAMES.items():
            for i, r in enumerate(RADAR_LIST):
                a, c, b = self.lab(r, "ens", self.D.severe(g)), self.lab(r, "ens", "best"), self.boots()[g, r]
                rows.append([name if i == 0 else "", TITLE[r], ci(self.B.mean(a["err"] - c["err"], a["who"]), 2, sg),
                             *(ci(p(b[k])) for k in ("ale", "epi", "tot", "sqi"))])
            rows.append(MID)
        cap = (r"Degradation detection with subject-bootstrap 95\,\% CIs (most severe level, best-case windows, deep ensemble; "
               r"SQI: classical FFT estimator); point estimates as in Table~\ref{tab:auroc}.")
        head = (r"Degradation & Radar & $\Delta$MAE (br/min) & AUROC $\sale$ & AUROC $\sepi$ & AUROC $\stot$ & AUROC SQI "
                r"\\ \midrule")
        return table("table*", cap, "tab:aurocfull", "scriptsize", 3, "@{}llccccc@{}", head, rows[:-1])

    def aurocdiff(self):
        rows = []
        for g, name in NAMES.items():
            for i, r in enumerate(RADAR_LIST):
                b = self.boots()[g, r]
                rows.append([name if i == 0 else "", TITLE[r]] + [
                    ci((b["epi"][0] - b[k][0], *np.percentile(b["epi"][1] - b[k][1], [2.5, 97.5])), 2, sg)
                    for k in ("ale", "tot", "sqi")])
            rows.append(MID)
        cap = (r"Paired differences of detection AUROC (most severe level, best case, deep ensemble) with subject-bootstrap "
               r"95\,\% CIs: $\sepi$ minus $\sale$, minus $\stot$ and minus the classical SQI.")
        head = r"Degradation & Radar & $\sepi-\sale$ & $\sepi-\stot$ & $\sepi-$SQI \\ \midrule"
        return table("table", cap, "tab:aurocdiff", "scriptsize", 3, "@{}llccc@{}", head, rows[:-1])

    def aurocmethods(self):
        rows = [[name] + [n(auroc(self.D.get(r, m, self.D.severe(g))["u"], self.D.get(r, m, "best")["u"]))
                          for r in RADAR_LIST for m in NETS] for g, name in NAMES.items()]
        cap = (r"Detection AUROC of $\stot$ at the most severe level (best case) for MC dropout (MC), the deep ensemble (ens.) "
               r"and deep evidential regression (DER).")
        head = (r" & \multicolumn{3}{c}{Novelda} & \multicolumn{3}{c}{UMAIN} & \multicolumn{3}{c}{FMCW} \\" "\nDegradation"
                + " & MC & ens. & DER" * 3 + r" \\ \midrule")
        return table("table", cap, "tab:aurocmethods", "scriptsize", 2.5, "@{}lccccccccc@{}", head, rows)

    def cov_severe(self, r, m, g):
        return intervals(self.lab(r, m, "best" if g == "clean" else self.D.severe(g)))[0]

    def covfull(self):
        rows, short = [], {"mc": "MC", "ens": "ens.", "der": "DER", "cls": "cls."}
        for r in RADAR_LIST:
            for i, m in enumerate(short):
                rows.append([TITLE[r] if i == 0 else "", short[m]] + [n(self.cov_severe(r, m, g)) for g in ("clean",) + HARM])
            rows.append(MID)
        mean = {(m, g): np.mean([self.cov_severe(r, m, g) for r in RADAR_LIST]) for m in ("ens", "cls") for g in
                ("clean", "vibration_rr")}
        cap = (r"Conformal RR coverage (95\,\% target) on the best-case windows \rev{with a reference (536 of 824)} per radar "
               r"and method: clean and at the most severe level of the harmful degradations (calibration on the two validation "
               r"participants of each fold). \rev{Mean of the three radars, clean and 3-mm vibration: ensemble "
               f"{n(mean['ens', 'clean'])} and {n(mean['ens', 'vibration_rr'])} (abstract and Section~\\ref{{M-sec:resC}} of the "
               f"main paper), classical {n(mean['cls', 'clean'])} and {n(mean['cls', 'vibration_rr'])}.}}")
        head = (r"Radar & Method & clean & thermal & impulsive & interf. & phase & gain & mov.\ clutter & range & body (CM) & "
                r"vib.\ (RR) \\ \midrule")
        return table("table*", cap, "tab:covfull", "footnotesize", 3, "@{}llcccccccccc@{}", head, rows[:-1])

    def pool(self, r, m, sets):
        L = [self.lab(r, m, s) for s in sets]
        return np.concatenate([d["u"] for d in L]), np.concatenate([d["err"] for d in L])

    def all_sets(self, groups=None):
        return [f"{g}:{l}" for g in (groups or NAMES) for l in self.D.levels[g]]

    def selective(self):
        rows = []
        for r in RADAR_LIST:
            for m, name in (("ens", r"ensemble, $\stot$"), ("cls", "classical, SQI")):
                u, e = self.pool(r, m, ["best"] + self.all_sets())
                rows.append([TITLE[r] if m == "ens" else "", name, n(e.mean()), n(keep_mae(u, e, .8)), n(keep_mae(u, e, .5)),
                             n(auroc(u[e > 2], u[e <= 2]))])
            rows.append(MID)
        cap = (r"Selective RR prediction under degradation: best-case windows, clean and every level of every degradation pooled "
               r"(78 versions of 824 windows). MAE of all windows and of the 80\,\% and 50\,\% with the lowest uncertainty; AUROC "
               r"of the uncertainty for $|e|>2$\,br/min (error-based detection).")
        head = r"Radar & Estimator, score & MAE & MAE@80 & MAE@50 & AUROC$_{>2}$ \\ \midrule"
        return table("table", cap, "tab:selective", "footnotesize", 3, "@{}llcccc@{}", head, rows[:-1])

    def withhold(self, r):
        """SQI threshold = median clean SNR of the two validation participants (all conditions)"""
        d, D = self.D.get(r, "cls", "test"), self.D
        thr = np.full(len(d["u"]), np.nan)
        for f in FOLDS:
            thr[D.fold == f] = 1 / np.median(1 / D.val[r, "cls", "rr", f]["u"])
        k, y = d["u"] <= thr, D.Y["rr"]
        ok = k & np.isfinite(y)
        per = [100 * k[D.code == c].mean() for c in D.people]
        return (100 * k.mean(), min(per), max(per), 100 * (1 - np.isin(np.unique(D.rec), D.rec[k]).mean()),
                100 * (np.abs(d["p"] - y)[ok] <= 2).mean())

    def selsub(self):
        rows = []
        for r in RADAR_LIST:
            harm = [s for s in self.all_sets() if max(self.lab(r, m, s)["err"].mean() - self.lab(r, m, "best")["err"].mean()
                                                      for m in ("ens", "cls")) > .5]
            sub = {"clean": ["best"], "harmful": harm, **{k: self.all_sets(g) for k, g in FAMILY.items()}}
            for i, (name, S) in enumerate(sub.items()):
                c = [self.pool(r, m, S) for m in ("ens", "cls")]
                rows.append([TITLE[r] if i == 0 else "", f"{name} ({len(S)})", " / ".join(n(e.mean()) for _, e in c),
                             " / ".join(n(keep_mae(u, e, .5)) for u, e in c),
                             " / ".join(n(100 * (e > 2).mean(), 0) for _, e in c)])
            rows.append(MID)
        av = "; ".join(f"{TITLE[r]} {a:.0f}\\,\\% kept (per subject {b:.0f}--{c:.0f}\\,\\%), {d:.0f}\\,\\% of recordings without "
                       f"output, {e:.0f}\\,\\% of kept windows within $\\pm$2\\,br/min" for r in RADAR_LIST
                       for a, b, c, d, e in [self.withhold(r)])
        cap = (r"Selective RR prediction (best case) by subset of degradation levels (number of levels in brackets; harmful: "
               r"$\Delta$MAE $>0.5$\,br/min for either estimator): MAE of all windows and of the 50\,\% least uncertain, and share "
               r"of windows with $|e|>2$\,br/min, ensemble / classical. Availability of SQI withholding with the threshold fixed "
               r"at the median SNR of \rev{the two validation participants of the fold} (clean, all conditions): " + av + ".")
        head = r"Radar & Subset & MAE & MAE@50 & $|e|>2$ (\%) \\ \midrule"
        return table("table", cap, "tab:selsub", "scriptsize", 3, "@{}llccc@{}", head, rows[:-1])

    def fuse(self, sets, m="ens"):
        """sets: radar -> set. Labelled predictions, uncertainties (3 x windows), y, participants."""
        L = [self.lab(r, m, sets[r]) for r in RADAR_LIST]
        return np.array([d["p"] for d in L]), np.array([d["u"] for d in L]), L[0]["y"], L[0]["who"], L[0]["i"]

    @staticmethod
    def ivw(P, U):
        w = 1 / U ** 2
        w /= w.sum(0)
        return (w * P).sum(0), w

    def fusion(self):
        rows, clean = [], {r: self.lab(r, "ens", "best")["err"].mean() for r in RADAR_LIST}
        P, U, y, _, _ = self.fuse(dict.fromkeys(RADAR_LIST, "best"))
        pick = lambda P, U: P[U.argmin(0), np.arange(P.shape[1])]
        c = [np.abs(x - y).mean() for x in (P.mean(0), self.ivw(P, U)[0], pick(P, U))]
        for j, r in enumerate(RADAR_LIST):
            acc = []
            for i, (g, name) in enumerate(NAMES.items()):
                P, U, y, who, _ = self.fuse({x: self.D.severe(g) if x == r else "best" for x in RADAR_LIST})
                f, w = self.ivw(P, U)[0], 1 / np.array([self.D.get(x, "ens", self.D.severe(g) if x == r else "best")["u"]
                                                        for x in RADAR_LIST]) ** 2
                w /= w.sum(0)                                                 # weights: all 824 windows
                e = [np.abs(x - y) for x in (P[j], P.mean(0), f, pick(P, U))]
                b = min(clean[x] for x in RADAR_LIST if x != r)
                q = self.B.ratio(e[2], e[1], who)
                acc.append([*(x.mean() for x in e), b, q[0]])
                rows.append([TITLE[r] if i == 0 else "", name, *(n(x) for x in acc[-1][:5]),
                             f"{sg(q[0], 0)} [{n(q[1], 0)}, {n(q[2], 0)}]", n(w[j].mean())])
            a = np.mean(acc, 0)
            rows += [r"\multicolumn{2}{r}{\emph{mean of 17}} & " + " & ".join(n(x) for x in a[:5]) + f" & {sg(a[5], 0)} & \\\\",
                     MID]
        cap = (r"RR fusion with one radar degraded at its most severe level and the other two clean (best case, deep ensemble; "
               r"br/min): degraded radar alone, plain mean, inverse-variance (ivw), minimum-$\sigma$ selection, best remaining "
               r"clean radar alone, ivw reduction versus the mean with subject-bootstrap 95\,\% CI, and mean ivw weight of the "
               f"degraded radar. Clean: mean {n(c[0])}, ivw {n(c[1])}, min-$\\sigma$ {n(c[2])}, best single radar "
               f"{n(min(clean.values()))}\\,br/min.")
        head = r"Degraded & Degradation & alone & mean & ivw & min-$\sigma$ & best clean & ivw vs mean (\%) & $w$ \\ \midrule"
        return table("table*", cap, "tab:fusion", "scriptsize", 3, "@{}llccccccc@{}", head, rows[:-1])

    def fuse_all(self, sets):
        P, U, y, who, i = self.fuse(sets)
        C, V, *_ = self.fuse(sets, "cls")
        pick = np.zeros(len(self.D.code), int)
        for f in FOLDS:
            v = [self.D.val[r, "ens", "rr", f] for r in RADAR_LIST]
            pick[self.D.fold == f] = np.argmin([np.nanmean(np.abs(x["p"] - self.D.Y["rr"][x["i"]])) for x in v])
        w = 1 / V ** 2
        out = [P.mean(0), np.median(P, 0), P[:2].mean(0), P[pick[i], np.arange(len(y))], self.ivw(P, U)[0], C[0], C[:2].mean(0),
               (w * C).sum(0) / w.sum(0)]
        return [np.abs(x - y).mean() for x in out], [RADAR_LIST[pick[self.D.fold == f][0]] for f in FOLDS]

    def fusionbase(self):
        clean, picks = self.fuse_all(dict.fromkeys(RADAR_LIST, "best"))
        one = lambda r, g: self.fuse_all({x: self.D.severe(g) if x == r else "best" for x in RADAR_LIST})[0]
        rows = [["none (clean)", *map(n, clean)]]
        rows += [[TITLE[r], *map(n, np.mean([one(r, g) for g in NAMES], 0))] for r in RADAR_LIST] + [MID]
        for r, g in (("novelda", "vibration_rr"), ("umain", "gain_drift"), ("novelda", "thermal"), ("fmcw", "vibration_rr")):
            rows.append([f"\\quad {TITLE[r]}: {NAMES[g]}", *map(n, one(r, g))])
        k = picks.count("novelda")
        cap = (r"RR fusion baselines (best case, br/min): network ensembles of the three radars fused by the plain mean, the "
               r"median, the mean of the two UWB radars, the single radar with the lowest validation-subject MAE in each fold "
               f"(Novelda in {'every fold' if k == 5 else f'{k} of 5 folds'}) and inverse-variance weights (ivw); classical "
               r"estimators: Novelda alone, UWB mean, and SNR$^2$-weighted mean of the three radars. Rows: no radar degraded, or "
               r"one radar degraded at the most severe level (mean over the 17 degradations), and four individual cases.")
        head = (r"Degraded radar & mean & median & UWB mean & val.\ pick & ivw & cls.\ Novelda & cls.\ UWB mean & cls.\ SQI-w. "
                r"\\ \midrule")
        return table("table*", cap, "tab:fusionbase", "footnotesize", 3.5, "@{}lcccccccc@{}", head, rows)

    def errdetfull(self):
        lev = {"clean": "clean", "thermal": r"thermal $-10$\,dB", "impulsive": "impulsive 0.1",
               "interference": r"interference $-10$\,dB", "phase_noise": "phase drift 1", "gain_drift": "gain drift 0.5",
               "moving_clutter": "moving clutter 3", "range_offset": "range offset 8",
               "body_motion": r"body motion (CM) 5\,mm", "vibration_rr": r"vibration (RR) 3\,mm"}
        rows = []
        for r in RADAR_LIST:
            for i, (g, name) in enumerate(lev.items()):
                a, b = self.err_row(r, g)
                rows.append([TITLE[r] if i == 0 else "", name] + [
                    "--" if np.isnan(a[j]) else f"{n(a[j], d)} / {n(b[j], d)}"
                    for j, d in ((0, 2), (1, 0), (2, 2), (3, 2), (4, 0), (5, 2), (6, 0), (7, 0), (8, 2))])
            rows.append(MID)
        cap = (r"Corruption detection vs.\ error detection (RR, best case, most severe level; ensemble $\stot$ / classical SQI). "
               r"MAE and share of inaccurate outputs ($|e|>2$\,br/min); AUROC for degraded vs.\ clean windows (corruption) and for "
               r"inaccurate vs.\ accurate outputs in the pooled clean and degraded windows (error); at a threshold \rev{set for "
               r"5\,\% alerts on the clean best-case windows of the fold's two validation participants}: share of output "
               r"retained, its MAE and inaccurate share, and share of recordings without output\rev{; @80: MAE after rejecting "
               r"the 20\,\% least certain windows}.")
        head = (r"Radar & Degradation & MAE & $|e|>2$ (\%) & AUROC corr. & AUROC err. & kept (\%) & MAE kept & $|e|>2$ kept (\%) & "
                r"no output (\%) & \rev{@80} \\ \midrule")
        return table("table*", cap, "tab:errdetfull", "scriptsize", 2.2, "@{}llccccccccc@{}", head, rows[:-1])

    def coverage(self):
        rows = []
        for r in list(RADAR_LIST) + ["constant"]:
            M = ("mc", "ens", "der", "cls") if r != "constant" else ("mean", "median")
            for i, m in enumerate(M):
                x = r if r != "constant" else "novelda"
                d = self.lab(x, m, "test")
                c, w = self.participants(d)
                cov, wid, score = intervals(d)
                raw = [n((d["err"] <= 1.96 * d["u"]).mean()), n(self.exact(x, m)[0].mean()) if (x, m, "rr", 0) in self.D.raw
                       else "--"] if m in NETS else ["--", "--"]
                rows.append([(TITLE.get(r, "Constant")) if i == 0 else "", LABEL[m], n(cov), f"{n(c.mean())}$\\pm${n(c.std(ddof=1))}",
                             n(c.min()), (c < .9).sum(), f"{n(wid, 1)} ({n(w.min(), 1)}--{n(w.max(), 1)})", n(score, 1),
                             f"{n(self.single(x, m, 'first'))} / {n(self.single(x, m, 'second'))}", *raw])
            rows.append(MID)
        cap = (r"Conformal RR coverage (95\,\% target, all conditions, all methods\rev{, 5{,}370 windows with a reference}). "
               r"\rev{Calibration on the fold's two validation participants}: window-weighted coverage; participant mean $\pm$ SD, "
               r"minimum and number of the 17 participants below 0.90; MPIW window-weighted and range of participant means, "
               r"br/min\rev{; interval score (width plus 40 times the distance by which the reference is missed; lower is better)}. "
               r"Single: calibration on only the first or only the second validation participant of each fold. Raw: Gaussian "
               r"multiplier 1.96 and \rev{exact quantiles of the Laplace mixture or Student-$t$}.")
        head = (r" & & & \multicolumn{3}{c}{Participants} & & & Single & \multicolumn{2}{c}{Raw} \\ \cmidrule(lr){4-6}"
                r"\cmidrule(lr){9-9}\cmidrule(lr){10-11}" "\n"
                r"Radar & Method & Coverage & mean$\pm$SD & min & $<$0.90 & MPIW (range) & Int.\ score & 1st / 2nd & Gauss. & exact "
                r"\\ \midrule")
        return table("table*", cap, "tab:coverage", "scriptsize", 3, "@{}llccccccccc@{}", head, rows[:-1])

    def reject(self):
        rows = []
        for r in RADAR_LIST:
            for i, m in enumerate(("ens", "mc", "der", "cls")):
                d = self.lab(r, m, "test")
                rows.append([TITLE[r] if i == 0 else "", LABEL[m]] + [n(keep_mae(d["u"], d["err"], 1 - x)) for x in
                                                                      (0, .1, .2, .3, .5)])
            rows.append(MID)
        J = json.load(open(os.path.join(OUT, "summary", "paper_numbers.json")))
        t = lambda k: "; ".join(f"{TITLE[r]} {ci(J[f'{k}|{r}'], 2, sg)}" for r in RADAR_LIST)
        cap = (r"\rev{RR MAE (br/min) after rejecting the same share of the least certain windows (all conditions, the same "
               r"5{,}370 windows for every method). Paired difference classical minus ensemble with subject-bootstrap 95\,\% CI: "
               f"MAE after rejecting 20\\,\\% {t('paired_mae80')}\\,br/min; Spearman $\\rho$ of uncertainty and error "
               f"{t('paired_rho')}.}}")
        head = r"Radar & Method & 0\,\% & 10\,\% & 20\,\% & 30\,\% & 50\,\% \\ \midrule"
        return table("table", cap, "tab:reject", "footnotesize", 4, "@{}llccccc@{}", head, rows[:-1])

    def exactq(self):
        rows, low, D = [], [], self.D
        for r in RADAR_LIST:
            for i, m in enumerate(("ens", "mc", "der")):
                X, d = self.exact(r, m), self.lab(r, m, "test")
                o = np.argsort(X[4])
                X = X[:, o]
                assert (X[4] == d["i"]).all()
                h2, who = np.full(len(D.code), np.nan), d["who"]                # score |e| / exact one-sided half-width
                num = np.full(len(D.code), np.nan)
                for f in FOLDS:
                    t = np.flatnonzero(D.fold == f)
                    v = D.val[r, m, "rr", f]
                    y = D.Y["rr"][v["i"]]
                    side = lambda raw, p, y: np.where(y >= p, self.quant(raw, m)[1] - p, p - self.quant(raw, m)[0])
                    k = np.isfinite(y)
                    q = qhat((np.abs(y - v["p"]) / side(D.raw[r, m, "val", f], v["p"], y))[k])
                    p, yt = D.get(r, m, "test")["p"][t], D.Y["rr"][t]
                    lo, hi = self.quant(D.raw[r, m, "rr", f], m)
                    h2[t] = np.abs(yt - p) <= q * np.where(yt >= p, hi - p, p - lo)
                    num[t] = q * (hi - lo)
                c2, w2 = h2[d["i"]], num[d["i"]]
                c, w, _ = intervals(d)
                rows.append([TITLE[r] if i == 0 else "", LABEL[m], n(d["err"].mean()), n((d["err"] <= 1.96 * d["u"]).mean()),
                             n(X[0].mean()), n(3.92 * d["u"].mean(), 1), n(X[1].mean(), 1), n(np.median(X[2])) + r"$\stot$",
                             n(np.median(X[3]), 3), f"{n(c)} ({n(w, 1)})", f"{n(c2.mean())} ({n(w2.mean(), 1)})"])
                if m == "ens":
                    a = np.array([[X[0][who == s].mean(), c2[who == s].mean()] for s in np.unique(who)])
                    low.append(f"{TITLE[r]} raw {n(a[:, 0].mean())} / {n(a[:, 0].min())} / {(a[:, 0] < .9).sum()}, conformal "
                               f"{n(a[:, 1].mean())} / {n(a[:, 1].min())} / {(a[:, 1] < .9).sum()}")
            rows.append(MID)
        cap = (r"Exact predictive quantiles (RR, all conditions, labelled test windows)\rev{, computed from the saved outputs of "
               r"the networks of the main paper}. Raw: coverage and mean width of the 95\,\% interval from the Gaussian "
               r"multiplier 1.96 and from the exact equal-tailed 2.5/97.5\,\% quantiles of the Laplace mixture "
               r"$\frac1M\sum_m\mathrm{Laplace}(\mu_m,b_m)$ \rev{(ensemble, MC dropout) or the Student-$t$ (evidential)}; exact "
               r"half-width in units of $\stot$ and its asymmetry $|(q_{97.5}-\hat y)-(\hat y-q_{2.5})|/(q_{97.5}-q_{2.5})$ "
               r"(medians). Conformal: score $|e|/\stot$ (main paper) or $|e|$ divided by the exact one-sided half-width. "
               r"\rev{Participant level, ensemble, exact quantiles (mean / min / number $<$0.90): " + "; ".join(low) + ".}")
        head = (r" & & & \multicolumn{2}{c}{Raw coverage} & \multicolumn{2}{c}{Raw width (br/min)} & \multicolumn{2}{c}{Exact "
                r"interval} & \multicolumn{2}{c}{Conformal coverage (MPIW)} \\ \cmidrule(lr){4-5}\cmidrule(lr){6-7}"
                r"\cmidrule(lr){8-9}\cmidrule(lr){10-11}" "\n"
                r"Radar & Method & MAE & Gauss. & exact & Gauss. & exact & half-width & asym. & $|e|/\stot$ & exact score \\ \midrule")
        return table("table*", cap, "tab:exactq", "scriptsize", 3, "@{}llccccccccc@{}", head, rows[:-1])

    def confcls(self):
        rows, G = [], ("clean", "thermal", "phase_noise", "gain_drift", "body_motion", "vibration_rr")
        for r in RADAR_LIST:
            for m, name in (("ens", "ens."), ("cls", "cls.")):
                d = self.lab(r, m, "test")
                c, w, _ = intervals(d)
                rows.append([TITLE[r] if m == "ens" else "", name, n(c), n(w, 1), (self.participants(d)[0] < .9).sum(),
                             *(n(self.cov_severe(r, m, g)) for g in G)])
            rows.append(MID)
        J = json.load(open(os.path.join(OUT, "summary", "paper_numbers.json")))
        t = lambda k, z="": ", ".join(ci(J[f"{k}|{r}{z}"], 1, sg) for r in RADAR_LIST)
        cap = (r"Split-conformal 95\,\% RR intervals of the deep ensemble (score $|e|/\stot$) and of the classical FFT estimator "
               r"(score $|e|\cdot\mathrm{SNR}$), both calibrated on the fold's two validation participants (clean, all "
               r"conditions): coverage and mean width (br/min) on \rev{the same 5{,}370 labelled test windows}, number of the 17 "
               r"participants below 0.90, coverage on clean best-case windows and at the most severe level of five "
               r"degradations. \rev{Paired differences with subject-bootstrap 95\,\% CI (Novelda, UMAIN, FMCW; br/min): width, "
               f"classical minus ensemble, {t('paired_width')}; interval score, ensemble minus constant median, "
               f"{t('paired_winkler', '|ens-median')}, classical minus constant median, {t('paired_winkler', '|cls-median')}, and "
               f"classical minus ensemble, {t('paired_winkler', '|cls-ens')} (negative: the first method is better).}}")
        head = (r" & & \multicolumn{3}{c}{all conditions} & \multicolumn{6}{c}{best case: clean and most severe level} \\" "\n"
                r"Radar & & PICP & MPIW & part.\ $<$0.90 & clean & thermal & phase drift & gain drift & body motion (CM) & vibration "
                r"(RR) \\ \midrule")
        return table("table*", cap, "tab:confcls", "footnotesize", 3, "@{}llccccccccc@{}", head, rows[:-1])

    def conditions(self):
        M, rows = self.D.M, []
        S = [np.isclose(M["distance"], .5), np.isclose(M["distance"], 1.5), M["angle"] == 0, M["angle"] != 0,
             M["activity"] == "still", M["activity"] == "phone"]
        for v in ("rr", "hr"):
            for r in RADAR_LIST:
                d, e = self.D.get(r, "ens", "test", v), None
                e = np.abs(d["p"] - self.D.Y[v])
                for i, (x, name) in enumerate(((e, "MAE"), (d["a"], r"$\sale$"), (d["e"], r"$\sepi$"))):
                    rows.append([v.upper() if i == 0 and r == "novelda" else "", f"{TITLE[r]} {name}",
                                 *(n(x[s & np.isfinite(e)].mean()) for s in S)])
            rows.append(MID)
        cap = (r"Deep ensemble per recording condition (17 unseen subjects; RR: windows with a reference, HR: all test windows): MAE, mean $\sale$ and mean $\sepi$ "
               r"(br/min for RR, bpm for HR).")
        head = r"Vital & Radar / quantity & 0.5\,m & 1.5\,m & facing & turned 45$^\circ$ & still & phone use \\ \midrule"
        return table("table*", cap, "tab:cond", "footnotesize", 3.5, "@{}llcccccc@{}", head, rows[:-1])

    def loa_rows(self):
        out = {}
        for r in RADAR_LIST:
            d = self.lab(r, "ens", "test")
            rec = self.D.rec[d["i"]]
            u, j, inv = np.unique(rec, return_index=True, return_inverse=True)
            g = lambda x: np.bincount(inv, x) / np.bincount(inv)
            p, y, who = g(d["p"]), g(d["y"]), d["who"][j]
            m = p - y
            idx = [np.flatnonzero(who == c) for c in self.D.people]
            b = []
            for w in np.random.default_rng(0).integers(0, 17, (2000, 17)):
                x = m[np.concatenate([idx[c] for c in w])]
                b.append([x.mean(), x.mean() - 1.96 * x.std(ddof=1), x.mean() + 1.96 * x.std(ddof=1)])
            q, s = np.percentile(b, [2.5, 97.5], 0), m.std(ddof=1)
            ccc = 2 * np.cov(y, p)[0, 1] / (y.var(ddof=1) + p.var(ddof=1) + (y.mean() - p.mean()) ** 2)
            out[r] = [len(u), ci((m.mean(), *q[:, 0])), *(f"{n(m.mean() + k * 1.96 * s)} [{n(q[0, i], 1)}, {n(q[1, i], 1)}]" for i, k
                                                           in ((1, -1), (2, 1))),
                      n(100 * (np.abs(m) <= 2).mean(), 0), n(100 * (d["err"] <= 2).mean(), 0), n(ccc)]
        return out

    def loa(self):
        """classical rows are unchanged; the three ensemble rows are replaced, and in R2 the enrolment rule is the reported (nested)
        one of hr_table.py (the R1 row belonged to the rule with fixed T = 60, h = 6 bpm)"""
        t, new = open(os.path.join(R1, "r4_loa.tex")).read(), self.loa_rows()
        for r in RADAR_LIST:
            row = f"RR, ensemble, {TITLE[r]} & " + " & ".join(f"\\rev{{{c}}}" for c in map(str, new[r])) + " \\\\"
            t, k = re.subn(rf"RR, ensemble, {TITLE[r]} &.*?\\\\", lambda _: row, t)
            assert k == 1
        if self.D.src != "r1":
            a = json.load(open(os.path.join(ROOT, "results", "rebuilt", "hr_table.json")))["rule nested"]["agreement"]
            c = [f"{n(a[k])} [{n(a[k + '_ci'][0], d)}, {n(a[k + '_ci'][1], d)}]" for k, d in (("bias", 2), ("lower", 1), ("upper", 1))]
            row = (r"HR, enrolment rule\rev{, nested}$^*$ & 1013 & " + " & ".join(f"\\rev{{{x}}}" for x in c + [n(a["rec_within"], 0)])
                   + f" & {n(a['win_within'], 0)} & \\rev{{{n(a['ccc'])}}} \\\\")
            t, k = re.subn(r"HR, enrolment rule\$\^\*\$ &.*?\\\\", lambda _: row, t)
            assert k == 1
        return t

    def refsens(self):
        """only the column of the Novelda ensemble changes"""
        M, d, t = self.D.M, self.D.get("novelda", "ens", "test"), open(os.path.join(R1, "r5_refsens.tex")).read()
        a, b = M["rr_depth"].astype(float), M["rr_ppg"].astype(float)
        ref = {f"agree $<${k}": np.where(np.abs(a - b) < k, (a + b) / 2, np.nan) for k in (1, 2, 3, 5)}
        ref.update({"mean, no": (a + b) / 2, "depth camera alone": a, "PPG modulation": b})
        out = []
        for line in t.replace(r"\rev{(Full", "(Full").replace("}}\\label{tab:refsens}", "}\\label{tab:refsens}").split("\n"):
            for k, y in ref.items():
                if line.startswith(k):
                    c = line.split(" & ")
                    assert len(c) == 13
                    e = np.abs(d["p"] - y)
                    c[5], c[11] = f"\\rev{{{n(np.nanmean(e[self.D.best]))}}}", f"\\rev{{{n(np.nanmean(e))}}}"
                    line = " & ".join(c)
            out.append(line)
        return "\n".join(out).replace(r"{\revcolor\begin{tabular}", r"{\begin{tabular}")

    def reference(self):
        """only the ensemble columns of the lower table change"""
        M, t = self.D.M, open(os.path.join(R1, "r4_reference.tex")).read()
        y, rej = M["rr_depth"].astype(float), ~np.isfinite(self.D.Y["rr"])
        for r in RADAR_LIST:
            e = np.abs(self.D.get(r, "ens", "test")["p"] - y)
            line = [x for x in t.split("\n") if x.startswith(TITLE[r] + " &")]
            assert len(line) == 1
            c = line[0].split(" & ")
            c[1], c[4] = f"\\rev{{{n(e.mean())}}}", f"\\rev{{{n(e[rej].mean())}}}"
            t = t.replace(line[0], " & ".join(c))
        return t.replace(r"\rev{(8.2: band-edge artefact, Section~\ref{sup:acq})}", r"(8.2: band-edge artefact, "
                                                                                    r"Section~\ref{sup:acq})")

    def paired(self):
        """upper part (clean data) rebuilt; lower part (classical estimator only) from classical_draws.py"""
        t = open(os.path.join(R1, "r5_paired.tex")).read()
        P = {}
        for s in ("test", "best"):
            E = {(r, m): self.lab(r, m, s)["err"] for r in RADAR_LIST for m in ("ens", "cls", "mean")}
            F, U, y, who, _ = self.fuse(dict.fromkeys(RADAR_LIST, s))
            iv, md = np.abs(self.ivw(F, U)[0] - y), np.abs(np.median(F, 0) - y)
            for r in RADAR_LIST:
                T = TITLE[r]
                P[s, f"{T}: classical vs ens."] = E[r, "cls"], E[r, "ens"]
                P[s, f"{T}: classical vs const."] = E[r, "cls"], E[r, "mean"]
                P[s, f"{T}: ensemble vs const."] = E[r, "ens"], E[r, "mean"]
            P[s, "IV fusion vs classical Novelda"] = iv, E["novelda", "cls"]
            P[s, "IV fusion vs ensemble Novelda"] = iv, E["novelda", "ens"]
            P[s, "IV fusion vs median"] = iv, md
            for k in [k for k in P if k[0] == s]:
                a, b = P[k]
                m = self.B.mean(a - b, who)
                better = sum((a - b)[who == c].mean() < 0 for c in self.D.people)
                P[k] = f"{n(a.mean())} vs {n(b.mean())} & {ci(m, 2, sg)} & {better}/17"
        rows = [f"all cond. & {k} & {P['test', k]} & best case & {k} & {P['best', k]} \\\\" for s, k in P if s == "test"]
        a, b = t.index(r"\midrule" + "\n") + len(r"\midrule" + "\n"), t.index(r"\bottomrule")
        t = t[:a] + "\n".join(rows) + "\n" + t[b:]
        t = t.replace(r"\caption{\rev{Paired", r"\caption{Paired").replace("criterion).}}", "criterion).}")
        head, tail = t.split(r"\\[6pt]")
        tail = tail.replace(r"{\revcolor\begin{tabular}", r"{\begin{tabular}")
        if self.D.src == "r2":
            i, j = tail.index(r"\midrule" + "\n") + len(r"\midrule" + "\n"), tail.index(r"\bottomrule")
            new = open(os.path.join(DRAWS, "r5_paired_bottom.tex")).read().strip().split("\n")
            tail = tail[:i] + "\n".join(mark(tail[i:j].strip().split("\n"), new)) + "\n" + tail[j:]
        return head + r"\\[6pt]" + tail

    def sqi_rule(self, r):
        lo, hi = np.full(len(self.D.code), np.nan), np.full(len(self.D.code), np.nan)
        for f in FOLDS:
            lo[self.D.fold == f], hi[self.D.fold == f] = np.percentile(1 / self.D.val[r, "cls", "rr", f]["u"], [2.5, 97.5])

        def rate(s):
            x, i = 1 / self.D.get(r, "cls", s)["u"], self.D.idx(s)
            return 100 * (x < lo[i]).mean(), 100 * (x > hi[i]).mean()
        return rate

    def twosided(self):
        R = {r: self.sqi_rule(r) for r in RADAR_LIST}
        row = lambda name, s: [name] + [n(x, 0) for r in RADAR_LIST for x in R[r](s)]
        rows = [row("clean (best case)", "best"), MID] + [row(name, self.D.severe(g)) for g, name in NAMES.items()]
        fa = ", ".join(f"{TITLE[r]} {n(a, 1)}/{n(b, 1)}" for r in RADAR_LIST for a, b in [R[r]("test")])
        vib = "; ".join(f"{TITLE[r]} " + " / ".join(n(R[r](f"vibration_rr:{x}")[1], 0) for x in self.D.levels["vibration_rr"])
                        for r in RADAR_LIST)
        cap = (r"Two-sided SQI rule. Per fold, the 2.5th and 97.5th percentiles of the clean SNR of the all-condition windows of "
               r"\rev{the two validation participants} are thresholds; a window is flagged as too noisy (low) or implausibly "
               r"clean (high). Rows: \% of best-case windows flagged at the most severe level of each degradation. False alarms on "
               r"all clean test windows (low/high, \%\rev{; nominal 2.5/2.5}): " + fa + r". High flags under breathing-band "
               r"vibration at 0.1/0.3/1/3\,mm: " + vib + r"\,\%.")
        head = (r" & \multicolumn{2}{c}{Novelda} & \multicolumn{2}{c}{UMAIN} & \multicolumn{2}{c}{FMCW} \\" "\n"
                r"Degradation & low & high & low & high & low & high \\ \midrule")
        return table("table", cap, "tab:twosided", "scriptsize", 3, "@{}lcccccc@{}", head, rows)

    def seeds(self):
        """three earlier training runs (predictions of two of them no longer available) and the networks of the paper"""
        t = open(os.path.join(R1, "r4_seeds.tex")).read()
        G = ("thermal", "interference", "phase_noise", "gain_drift", "vibration_rr")
        for r in RADAR_LIST:
            d, c = self.lab(r, "ens", "test"), self.lab(r, "ens", "best")
            v = [d["err"].mean(), spearmanr(d["u"], d["err"])[0], keep_mae(d["u"], d["err"], .8), c["err"].mean()]
            v += [self.lab(r, "ens", self.D.severe(g))["err"].mean() - c["err"].mean() for g in G]
            v += [auroc(self.D.get(r, "ens", self.D.severe(g))["u"], self.D.get(r, "ens", "best")["u"]) for g in
                  ("thermal", "vibration_rr")]
            line = [x for x in t.split("\n") if x.startswith(TITLE[r] + " &")][0]
            t = t.replace(line, line + "\n\\rev{\\quad this paper} & " + " & ".join(f"\\rev{{{n(x)}}}" for x in v) + r" \\")
        a, b = t.index(r"\caption{"), t.index(r"\label{tab:seedvar}")
        cap = (r"\caption{Training-seed variability of the RR deep ensemble\rev{. Rows with ranges: mean [min, max] over three "
               r"earlier training runs of the same configuration with different seeds, whose weights were not kept; they only "
               r"show the spread between runs. ``This paper'': the networks of all other tables, tested on new noise draws}. All "
               r"conditions: MAE (br/min), Spearman $\rho$ of $\stot$ with $|e|$, MAE@80; best case: clean MAE, $\Delta$MAE at the "
               r"most severe level of five degradations (thermal, interference, phase drift, gain drift, breathing-band "
               r"vibration) and detection AUROC of $\stot$ for thermal noise and breathing-band vibration.}")
        return t[:a] + cap + t[b:]

    def netextra(self):
        """motion rows from the networks of the paper; receiver-noise rows from an earlier run (not repeatable)"""
        old = [x for x in open(os.path.join(R1, "r3_netextra.tex")).read().split("\n") if x.startswith((" & white", " & fast-time"))]
        rows, L = [], ("0.2", "0.5", "1", "2", "5")
        for i, r in enumerate(RADAR_LIST):
            c = self.lab(r, "ens", "best")["err"].mean()
            for j, (g, name) in enumerate((("body_motion", "CM"), ("body_motion_body", "body"))):
                cells = [f"{sg(self.lab(r, 'ens', f'{g}:{x}')['err'].mean() - c, 1)} / "
                         f"{n(auroc(self.D.get(r, 'ens', f'{g}:{x}')['u'], self.D.get(r, 'ens', 'best')['u']))}" for x in L]
                rows.append([TITLE[r] if j == 0 else "", name] + [f"\\rev{{{x}}}" for x in cells] + [""])
            rows += [x.replace("& white", "& white$^\\dagger$").replace("& fast-time", "& fast-time$^\\dagger$").replace(
                r"\\ \midrule", r"\\") for x in old[2 * i:2 * i + 2]] + [MID]
        cl = ", ".join(f"{TITLE[r]} {n(self.lab(r, 'ens', 'best')['err'].mean())}" for r in RADAR_LIST)
        cap = (r"Deep ensemble, RR on the best-case windows: $\Delta$MAE (br/min) / detection AUROC of $\stot$ at each level. "
               r"Common-mode (CM) vs.\ body-only motion at 0.2, 0.5, 1, 2, 5\,mm \rev{(networks of the main paper; clean MAE "
               + cl + r"\,br/min). $^\dagger$Earlier training run of the same configuration whose weights were not kept (clean MAE "
               r"1.11, 1.28, 2.02\,br/min)}: receiver noise white across bins vs.\ injected in fast time before the UWB filter at "
               r"SNR 20, 10, 5, 0, $-5$, $-10$\,dB (identical for FMCW, whose bins come from an FFT)\rev{; only the comparison "
               r"between these two rows is used}.")
        head = r"Radar & Model & \multicolumn{6}{c}{level (mild $\rightarrow$ severe)} \\ \midrule"
        return table("table*", cap, "tab:netextra", "footnotesize", 3, "@{}llcccccc@{}", head, rows[:-1]).replace(
            r"{\revcolor\begin{tabular}", r"{\begin{tabular}")

    def splits(self):
        D, S, rows = self.D, self.D.M["split"], []
        for f in FOLDS:
            c = [", ".join(sorted(set(D.code[S[:, f] == k].tolist()))) for k in range(3)]
            w = " / ".join(f"{(S[:, f] == k).sum():,}".replace(",", "{,}") for k in range(3))
            l = " / ".join(f"{((S[:, f] == k) & np.isfinite(D.Y['rr'])).sum():,}".replace(",", "{,}") for k in range(3))
            rows.append([f + 1, *c, w, l])
        cap = (r"\rev{Participants of the five folds. Every participant is tested in exactly one fold; the three sets of a fold "
               r"are disjoint. Windows per radar: training / validation / test. Networks are trained on every second training "
               r"window. The codes S01--S17 are those of the shared predictions and differ from the display order of other "
               r"tables and figures.}")
        head = r"Fold & Training & Validation (calibration) & Test & Windows & With RR reference \\ \midrule"
        return table("table*", cap, "tab:splits", "scriptsize", 3,
                     r"@{}c>{\raggedright\arraybackslash}p{2.35in}ccll@{}", head, rows)

    def leakage(self):
        import csv
        R = {(x["radar"], x["degradation"], float(x["level"])): x for r in ("novelda", "umain") for x in
             csv.DictReader(open(os.path.join(OUT, f"leakage_{r}.csv")))}
        name = {"gain_drift": "gain drift (rel.\\ SD)", "phase_noise": r"phase drift (rad/$\sqrt{\mathrm s}$)",
                "vibration_rr": "vibration, breathing band (mm)", "body_motion": "body motion, common mode (mm)"}
        const, rows = self.lab("novelda", "mean", "best")["err"].mean(), []
        for g, t in name.items():
            for i, l in enumerate(sorted({k[2] for k in R if k[1] == g})):
                row = [t if i == 0 else "", f"{l:g}"]
                for r in ("novelda", "umain"):
                    x = R[r, g, l]
                    v = lambda k: float(x[k])
                    m = f"{v('mae'):.2f}"
                    row += [f"{v('measured'):.2f}", f"{v('ratio_fixed'):.2f} [{v('ratio_fixed_q25'):.2f}, "
                            f"{v('ratio_fixed_q75'):.2f}]", f"{v('ratio_signed'):.1f}" if x["ratio_signed"] else "--",
                            f"\\textbf{{{m}}}" if v("mae") > const else m]
                rows.append(row)
            rows.append(MID)
        cap = (r"\rev{Leakage model against real windows (824 best-case windows per UWB radar, three new random draws per level): "
               r"measured in-band leakage relative to breathing; its ratio to the projection model (disturbance terms of "
               r"(\ref{M-eq:leak}) projected on the breathing arc; median [interquartile range]) and to the short form "
               r"(\ref{M-eq:eta}) (median; exact in-band RMS of a sinusoid for vibration, no such form for body motion, which "
               r"contains random jerks). Ratio 1: agreement; $>$1: the model underestimates. MAE: classical RR error (br/min, mean "
               f"of the three draws), bold where it exceeds the constant ({n(const)}). All levels are simulated stress levels.}}")
        head = (r" & & \multicolumn{4}{c}{Novelda} & \multicolumn{4}{c}{UMAIN} \\ \cmidrule(lr){3-6}\cmidrule(lr){7-10}" "\n"
                r"Disturbance & level" + r" & leakage & projection & short form & MAE" * 2 + r" \\ \midrule")
        return table("table*", cap, "tab:leakage", "scriptsize", 3, "@{}llcccccccc@{}", head, rows[:-1])


FILES = dict(uq="main_uq", calib="main_calib", errdet="main_errdet", auroc_main="rev_auroc_main", auroc_full="rev_auroc_full",
             aurocdiff="r3_aurocdiff", aurocmethods="r4_aurocmethods", covfull="r4_coverage", selective="r3_selective",
             selsub="r4_selective", fusion="rev_fusion", fusionbase="r3_fusion", errdetfull="r5_errdet",
             coverage="rev_coverage", reject="r6_reject", exactq="r5_exactq", confcls="r4_confcls", conditions="conditions",
             loa="r4_loa", refsens="r5_refsens", reference="r4_reference", paired="r5_paired", twosided="r3_twosided",
             seeds="r4_seeds", netextra="r3_netextra", splits="r6_splits", leakage="r6_leakage")
NOISE = dict(uqaug="uq_aug", augdelta="aug_delta")                              # networks with noise-augmented training


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", default="r2", choices=("r1", "r2"))
    ap.add_argument("--only", nargs="*", default=[*FILES, *NOISE])
    ap.add_argument("--cache", default="", help="pickle of the loaded predictions, written if missing")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    def load(aug):
        path = a.cache and a.cache + ("" if aug == "none" else "." + aug)
        if path and os.path.exists(path):
            return pickle.load(open(path, "rb"))
        D = Data(a.src, aug, alert="other" if a.src == "r1" else "val")
        if path:
            pickle.dump(D, open(path, "wb"))
        return D

    T = Tables(load("none"))
    N = Tables(load("noise"), T) if set(a.only) & set(NOISE) else None
    for k in a.only:
        if a.src == "r1" and k in ("exactq", "splits", "leakage", "reject", "seeds", "netextra"):
            continue
        name = {**FILES, **NOISE}[k]
        with open(os.path.join(a.out, name + ".tex"), "w") as fh:
            fh.write(getattr(N if k in NOISE else T, k)())
        print("written", name, flush=True)


if __name__ == "__main__":
    main()
