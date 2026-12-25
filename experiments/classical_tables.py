"""Supplementary tables of the classical estimators that need no new simulation (CPU, about 20 s).
    python experiments/classical_tables.py --out DIR [--only survey_novelda_rr ...]
Input: results/survey_<radar>_best.npz and results/survey_<radar>_all_clean.npz (radarnoise.survey) and the labels of
data/novelda_w40_s2.npz. Writes one .tex file per table and classical_tables.json with the unrounded values:
    classical_clean, classical_real, survey_<radar>_<vital> (six), r3_breakdown, r5_retention,
    and the classical rows of r4_loa, r4_reference and r5_refsens (reference_rows.json, no .tex; tables.py keeps these rows).
The numbers of Table tab:clean of the supplement (selected estimator per fold) are printed as well.
Rewritten on 25 Dec 2026; the original scripts are lost.
"""
import argparse
import json
import os

import numpy as np

from common import FOLDS, RADAR_LIST, ROOT, codes, windows
from radarnoise.data import split
from radarnoise.noise import NOISES
from tabledata import Boot

TITLE = {"novelda": "Novelda", "umain": "UMAIN", "fmcw": "FMCW"}
NAME = {"phase_noise": "phase drift", "iq_imbalance": "IQ imbalance", "multipath": "slow-time echo", "body_motion": "body motion (CM)",
        "vibration_hr": "vibration (HR)", "vibration_rr": "vibration (RR)", "crop": "window crop"}
TOL, UNIT, COL = {"rr": 2, "hr": 5}, {"rr": "br/min", "hr": "bpm"}, {"rr": 0, "hr": 1}
esc = lambda s: s.replace("_", r"\_")
num = lambda s: s.replace("-", "$-$")


class Survey:
    """predictions of radarnoise.survey; the constant is the mean label of the training participants of each fold"""
    def __init__(self, radar, cond="best"):
        Z = np.load(os.path.join(ROOT, "results", f"survey_{radar}_{cond}.npz"), allow_pickle=True)
        self.cfg, self.est = [str(c) for c in Z["configs"]], [str(e) for e in Z["estimators"]]
        self.pred, self.const, self.fold, self.index = Z["pred"].astype(float), Z["constant"].astype(float), Z["fold"], Z["index"]
        self.Y = {v: Z[v].astype(float) for v in ("rr", "hr")}
        self.meta = {k: Z[k] for k in ("distance", "angle", "activity")}
        self.who = codes(Z["subject"])

    def err(self, est, cfg="clean|0"):
        v = est[:2]
        p = self.const[:, COL[v]] if est.endswith("constant") else self.pred[self.cfg.index(cfg), self.est.index(est)]
        return np.abs(p - self.Y[v])

    def names(self, v):
        return [e for e in self.est if e.startswith(v + "_")]

    def levels(self, noise):
        return [c for c in self.cfg if c.startswith(noise + "|")]


def selected(S, use, v):
    """per fold: the candidate with the lowest clean MAE on the windows use[fold] (True = used for the selection)"""
    return [min(S.names(v), key=lambda e: np.nanmean(S.err(e)[use[f]])) for f in FOLDS]


def tabular(env, cap, label, size, sep, cols, body):
    return (f"\\begin{{{env}}}[!htb]\n\\caption{{{cap}}}\\label{{{label}}}\n\\centering\\{size}\n\\setlength{{\\tabcolsep}}{{{sep}pt}}\n"
            f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{{env}}}\n")


def classical_clean(B, J):
    L = []
    for r in RADAR_LIST:
        first = True
        for v in ("rr", "hr"):
            rows = [(np.nanmean(B[r].err(e)), e, B[r].err(e)) for e in B[r].names(v)]
            rows = sorted(rows, key=lambda x: x[0]) + [(np.nanmean(B[r].err(v + "_constant")), None, B[r].err(v + "_constant"))]
            for m, e, x in rows:
                w = 100 * (x[np.isfinite(x)] <= TOL[v]).mean()
                J[f"{r}|{e or v + '_constant'}"] = [m, w]
                L.append(f"{TITLE[r] if first else ''} & {esc(e) if e else 'constant (training mean)'} & {m:.2f} & {w:.0f}\\,\\% \\\\")
                first = False
        L.append(r"\midrule")
    cap = (r"Clean accuracy of every classical estimator, best-case test windows (MAE; share within 2\,br/min for RR and 5\,bpm for HR).")
    return tabular("table", cap, "tab:classclean", "footnotesize", 4, "@{}llcc@{}",
                   "Radar & Estimator & MAE & within \\\\ \\midrule\n" + "\n".join(L[:-1]))


def classical_real(A, J):
    M, L = A["novelda"].meta, []
    G = [np.isclose(M["distance"], .5), np.isclose(M["distance"], 1.5), M["angle"] == 0, M["angle"] != 0, M["activity"] == "still",
         M["activity"] == "phone"]
    for r in RADAR_LIST:
        for i, (v, e) in enumerate((v, e) for v in ("rr", "hr") for e in sorted(A[r].names(v)) + [v + "_constant"]):
            x = [np.nanmean(A[r].err(e)[g]) for g in G]
            J[f"{r}|{e}"] = x
            L.append(f"{TITLE[r] if i == 0 else ''} & {v.upper()} & {'constant' if e.endswith('constant') else esc(e)} & "
                     + " & ".join(f"{a:.2f}" for a in x) + r" \\")
        L.append(r"\midrule")
    n, k = len(M["distance"]), int(np.isfinite(A["novelda"].Y["rr"]).sum())
    t = lambda x: f"{x:,}".replace(",", "{,}")
    cap = (f"Classical estimators per recording condition (clean; HR: all {t(n)} windows, RR: the {t(k)} windows with an RR label): MAE of "
           "every estimator and of the constant baseline (br/min for RR, bpm for HR).")
    head = r"Radar & Vital & Estimator & 0.5\,m & 1.5\,m & facing & turned 45$^\circ$ & still & phone use \\ \midrule" + "\n"
    return tabular("table*", cap, "tab:classreal", "footnotesize", 4, "@{}lllcccccc@{}", head + "\n".join(L[:-1]))


def survey(S, r, v, e, J):
    const, clean, L = np.nanmean(S.err(v + "_constant")), np.nanmean(S.err(e)), []
    for g in [*NOISES, "crop"]:
        c = S.levels(g)
        m = [np.nanmean(S.err(e, x)) for x in c]
        lev = [x.split("|")[1] for x in c]
        J[f"{r}|{v}|{g}"] = dict(zip(lev, m))
        cell = ", ".join(f"\\textbf{{{num(a)}: {b:.2f}}}" if b >= const else f"{num(a)}: {b:.2f}" for a, b in zip(lev, m))
        star = "undefined" if clean >= const else next((a for a, b in zip(lev, m) if b >= const), "none")
        L.append(f"{NAME.get(g, g.replace('_', ' '))} & {clean:.2f} & {cell} & {star} \\\\")
    cap = (f"Complete classical survey, {TITLE[r]}, {v.upper()}: MAE ({UNIT[v]}) at every level (mild $\\rightarrow$ severe),\n"
           f"best-case test windows, estimator fixed on the \\rev{{participants not tested in the fold}} ({esc(e)});\n"
           f"bold = no better than the constant ({const:.2f}); $\\ell^*$ "
           + ("undefined: the clean MAE already exceeds the constant." if clean >= const else "= breakdown level."))
    return tabular("table*", cap, f"tab:survey{r}{v}", "footnotesize", 3, "@{}lcl l@{}",
                   "Degradation & Clean & Level: MAE & $\\ell^*$ \\\\ \\midrule\n" + "\n".join(L))


def breakdown(B, est, boot, J):
    L = []
    for g in [*NOISES, "crop"]:
        c = []
        for r in ("novelda", "umain"):
            S = B[r]
            k = np.isfinite(S.Y["rr"])
            d = {x.split("|")[1]: boot.mean((S.err(est[r, "rr"], x) - S.err("rr_constant"))[k], S.who[k]) for x in S.levels(g)}
            J[f"{r}|{g}"] = d
            c += [next((a for a, t in d.items() if t[0] >= 0), "none"), next((a for a, t in d.items() if t[1] > 0), "none")]
        if g == "vibration_rr":                                            # differs from the previous version of the paper (3)
            c[1] = f"\\rev{{{c[1]}}}"
        L.append(f"{NAME.get(g, g.replace('_', ' '))} & " + " & ".join(c) + r" \\")
    b = J["novelda|vibration_rr"]["1"]
    assert b[1] > 0                                                        # 200,000 bootstrap draws: +0.031; 2,000 draws: +0.025
    cap = ("RR breakdown level of the classical estimator on the UWB radars: first level whose MAE exceeds the\n"
           r"constant ($\ell^*$) and first level whose subject-bootstrap lower 95\,\% bound of MAE $-$ MAE$_{\mathrm{const}}$" "\n"
           r"exceeds zero ($\ell^*_{\mathrm b}$). Undefined for FMCW RR and for HR, where the clean MAE already exceeds the" "\nconstant."
           r" \rev{Novelda, vibration (RR) at 1\,mm: marginal, lower bound above zero in two of six draws" "\n"
           r"(Table~\ref{tab:paired}).}")
    head = (r" & \multicolumn{2}{c}{Novelda} & \multicolumn{2}{c}{UMAIN} \\" "\n"
            r"Degradation & $\ell^*$ & $\ell^*_{\mathrm b}$ & $\ell^*$ & $\ell^*_{\mathrm b}$ \\ \midrule" "\n")
    return tabular("table", cap, "tab:breakdown", "footnotesize", 4, "@{}lcccc@{}", head + "\n".join(L))


def retention(W, order, J):
    """order: the participants in the display order P01, P02, ... of the paper (codes S01-S17, see display_order)"""
    who, kept, gap = codes(W["subject"]), np.isfinite(W["rr"]), np.abs(W["rr_depth"].astype(float) - W["rr_ppg"])
    best, L = W["best_case"].astype(bool), []
    for i, s in enumerate(order):
        k = who == s
        J[f"P{i + 1:02d}"] = [int(k.sum()), 100 * kept[k].mean(), 100 * kept[k & best].mean(), gap[k].mean()]
    cell = lambda i: (lambda x: f"P{i + 1:02d} & {x[0]} & {x[1]:.0f} & {x[2]:.0f} & {x[3]:.2f}")(J[f"P{i + 1:02d}"])
    for i in range(9):
        L.append(cell(i) + " & " + (cell(i + 9) if i + 9 < len(order) else "& & & &") + r" \\")
    top = "\n".join(L)
    L = []
    for act, t in (("still", "still"), ("phone", "phone")):
        for ang, u in ((0, "facing"), (-45, r"$-45^\circ$"), (45, r"$+45^\circ$")):
            x = [100 * kept[(W["activity"] == act) & (W["angle"] == ang) & np.isclose(W["distance"], d)].mean() for d in (.5, 1.5)]
            J[f"{act}|{ang}"] = x
            L.append(f"{t}, {u} & {x[0]:.0f} & {x[1]:.0f} \\\\")
    cap = (r"Retention of the RR rule (\ref{M-eq:rrlabel}) by participant (all conditions and best case; mean absolute difference of the two "
           r"reference rates on all windows) and by condition (\%). Participants are coded P01--P17.")
    return (f"\\begin{{table}}[!htb]\n\\caption{{{cap}}}\\label{{tab:retention}}\n\\centering\\footnotesize\n\\setlength{{\\tabcolsep}}{{3pt}}\n"
            "{\\begin{tabular}{@{}lcccc@{\\hspace{10pt}}lcccc@{}}\n\\toprule\n"
            r"Part. & $N$ & all & best & $|\Delta|$ & Part. & $N$ & all & best & $|\Delta|$ \\ \midrule" f"\n{top}\n"
            "\\bottomrule\n\\end{tabular}}\\\\[6pt]\n{\\begin{tabular}{@{}lcc@{}}\n\\toprule\nCondition & 0.5\\,m & 1.5\\,m \\\\ \\midrule\n"
            + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")


def reference_rows(A, B, W, S, boot, J):
    """classical and constant entries of Tables tab:reference, tab:refsens and tab:loa"""
    a, b, y = W["rr_depth"].astype(float), W["rr_ppg"].astype(float), W["rr"].astype(float)
    best, d, ok = W["best_case"].astype(bool), a - b, np.isfinite(y)
    for t, k in (("all", ok | True), ("accepted", ok), ("rejected", ~ok)):
        J[f"reference|{t}"] = [int(k.sum()), d[k].mean(), 1.96 * d[k].std(ddof=1), np.abs(d[k]).mean()]
    P = {r: A[r].pred[0, A[r].est.index("rr_fft_snr")] for r in RADAR_LIST}
    back = np.argsort(A["novelda"].index)                                                        # survey order -> file order
    P = {r: p[back] for r, p in P.items()}

    def constant(lab):
        c = np.full(len(y), np.nan)
        for f in FOLDS:
            c[S[f][2]] = np.nanmean(lab[S[f][0]])
        return c
    for t, k in (("all", ok | True), ("rejected", ~ok)):                                         # against the depth camera
        J[f"depth|{t}"] = [np.abs(P[r] - a)[k].mean() for r in RADAR_LIST] + [np.abs(constant(y) - a)[k].mean()]
    lab = {f"agree {k}": np.where(np.abs(d) < k, (a + b) / 2, np.nan) for k in (1, 2, 3, 5)}
    lab.update({"mean": (a + b) / 2, "depth": a, "ppg": b})
    for t, x in lab.items():
        e, o = [np.abs(p - x) for p in (P["novelda"], P["umain"], constant(x))], []
        for m in (best, best | True):
            k = m & np.isfinite(x)
            o += [100 * k.sum() / m.sum(), np.abs(d[k]).mean(), *(q[k].mean() for q in e)]
        J[f"refsens|{t}"] = o
    rec, who = W["rec"], codes(W["subject"])
    for r in RADAR_LIST:                                                                         # one mean value per recording
        _, j, inv = np.unique(rec[ok], return_index=True, return_inverse=True)
        g = lambda x: np.bincount(inv, x) / np.bincount(inv)
        p, q, w = g(P[r][ok]), g(y[ok]), who[ok][j]
        m, idx, bs = p - q, [np.flatnonzero(w == c) for c in boot.people], []
        for z in np.random.default_rng(0).integers(0, 17, (2000, 17)):
            x = m[np.concatenate([idx[c] for c in z])]
            bs.append([x.mean(), x.mean() - 1.96 * x.std(ddof=1), x.mean() + 1.96 * x.std(ddof=1)])
        ci, s = np.percentile(bs, [2.5, 97.5], 0), m.std(ddof=1)
        J[f"loa|{r}"] = dict(n=len(m), bias=m.mean(), lower=m.mean() - 1.96 * s, upper=m.mean() + 1.96 * s, ci=ci.T.tolist(),
                             rec_within=100 * (np.abs(m) <= 2).mean(), win_within=100 * (np.abs(P[r] - y)[ok] <= 2).mean(),
                             ccc=2 * np.cov(q, p)[0, 1] / (q.var(ddof=1) + p.var(ddof=1) + (q.mean() - p.mean()) ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=[])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    B, A = {r: Survey(r) for r in RADAR_LIST}, {r: Survey(r, "all_clean") for r in RADAR_LIST}
    Z = windows()
    W = {k: Z[k] for k in ("hr", "rr", "rr_depth", "rr_ppg", "subject", "distance", "angle", "activity", "best_case", "fold", "rec")}
    S = {f: split(W, f) for f in FOLDS}
    est, J, T = {}, {k: {} for k in ("selected", "classical_clean", "classical_real", "survey", "r3_breakdown", "r5_retention", "rows")}, {}
    for r in RADAR_LIST:
        for v in ("rr", "hr"):
            # best-case windows of all participants not tested in the fold (training and validation): the only rule tried that gives the
            # published variants, the same in every fold; the 11-12 training participants alone change 4 of the 30 choices
            e = selected(B[r], {f: B[r].fold != f for f in FOLDS}, v)
            t = selected(B[r], {f: np.isin(B[r].index, S[f][0]) for f in FOLDS}, v)
            assert len(set(e)) == 1
            est[r, v] = e[0]
            J["selected"][f"{r}|{v}"] = dict(not_tested=e, training_only=t)
            x = B[r].err(est[r, v])
            x = x[np.isfinite(x)]
            print(f"tab:clean {r:8s} {v} {e[0]} in all folds (training participants only: {', '.join(t)}): MAE {x.mean():.2f}, within {100 * (x <= TOL[v]).mean():.0f} %")
    boot = Boot(np.unique(B["novelda"].who))
    T["classical_clean"], T["classical_real"] = classical_clean(B, J["classical_clean"]), classical_real(A, J["classical_real"])
    for r in RADAR_LIST:
        for v in ("rr", "hr"):
            T[f"survey_{r}_{v}"] = survey(B[r], r, v, est[r, v], J["survey"])
    T["r3_breakdown"] = breakdown(B, est, boot, J["r3_breakdown"])
    T["r5_retention"] = retention(W, display_order(W), J["r5_retention"])
    reference_rows(A, B, W, S, boot, J["rows"])
    for k, t in T.items():
        if not a.only or k in a.only:
            open(os.path.join(a.out, k + ".tex"), "w").write(t)
    json.dump(J, open(os.path.join(a.out, "classical_tables.json"), "w"), indent=1, default=float)
    print("written:", *(k for k in T if not a.only or k in a.only))


def display_order(W):
    """The paper codes the participants P01-P17 in the order of their first window in the data file."""
    s = codes(W["subject"])
    return list(dict.fromkeys(s.tolist()))


if __name__ == "__main__":
    main()
