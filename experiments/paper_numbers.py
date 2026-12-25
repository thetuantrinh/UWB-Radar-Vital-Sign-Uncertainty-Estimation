"""Summary numbers quoted in the paper, from pred.npz of the clean-trained runs (CPU, about 1 min).
All rules (qhat, alert threshold) come from the two validation participants of the same fold.
    python experiments/paper_numbers.py [--runs DIR] [--out FILE]   -> results/networks/summary/paper_numbers.json
"""
import argparse
import json
import os

import numpy as np
from scipy.stats import spearmanr

from common import FOLDS, OUT, RADAR_LIST, meta
from metrics import auroc, output, qhat

METH, ALPHA, REJECT = ("ens", "mc", "der", "cls", "mean", "median"), 0.05, (0, 10, 20, 30, 50)
SEVERE = {"thermal": "-10", "quantization": "4", "impulsive": "0.1", "interference": "-10", "phase_noise": "1.0",
          "iq_imbalance": "0.5", "gain_drift": "0.5", "frame_loss": "0.4", "timing_jitter": "20", "clock_drift": "5",
          "static_clutter": "40", "moving_clutter": "3", "multipath": "0.8", "range_offset": "8", "body_motion": "5",
          "body_motion_body": "5", "vibration_hr": "0.3", "vibration_rr": "3"}


def wquant(s, w, a=ALPHA):
    o = np.argsort(s)
    c = np.cumsum(w[o]) / w.sum()
    return s[o][min(np.searchsorted(c, 1 - a), len(s) - 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=OUT)
    ap.add_argument("--out", default="")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    M = meta()
    code, best, R = M["code"], M["best_case"], {}
    Y = {v: M[v].astype(float) for v in ("rr", "hr")}
    role = np.array(["train", "val", "test"])[M["split"]]
    R["splits"] = {f: {r: sorted(set(code[role[:, f] == r].tolist())) for r in ("train", "val", "test")} for f in FOLDS}
    R["windows"] = {f: {r: [int((role[:, f] == r).sum()), int(((role[:, f] == r) & np.isfinite(Y["rr"])).sum())]
                        for r in ("train", "val", "test")} for f in FOLDS}
    D, Q = {}, {}                                                             # Q: clean and degraded SNR per radar and fold
    for r in RADAR_LIST:
        for f in FOLDS:
            Z = dict(np.load(os.path.join(a.runs, "none", f"{r}_f{f}", "pred.npz"), allow_pickle=True))
            Q[r, f] = dict(i=Z["idx|test"], p=Z["test|cls|rr|pred"], test=Z["test|cls|rr|snr"], val=Z["val|cls|rr|snr"],
                           **{g: Z[f"noise:{g}:{l}|cls|rr|snr"] for g, l in SEVERE.items()})
            for v in ("rr", "hr"):
                for m in METH:
                    if m == "cls" and v == "hr":
                        continue
                    i = Z["idx|val"]
                    p, u, _, _ = output(Z, "val", m, v, len(i))
                    k = np.isfinite(Y[v][i])
                    s, who = np.abs(p - Y[v][i])[k] / u[k], code[i][k]
                    n = {c: (who == c).sum() for c in np.unique(who)}
                    q = dict(own=qhat(s), equal=wquant(s, np.array([1 / n[c] for c in who])),
                             first=qhat(s[who == sorted(n)[0]]), second=qhat(s[who == sorted(n)[1]]))
                    thr = np.quantile(u[k & best[i]], 0.95)
                    sets = {"test": ("test", Z["idx|test"])}
                    if v == "rr":
                        sets.update({f"{g}:{l}": (f"noise:{g}:{l}", Z["idx|best"]) for g, l in SEVERE.items()
                                     if f"noise:{g}:{l}|ens|rr|pred" in Z})
                    for name, (key, j) in sets.items():
                        p, u, _, _ = output(Z, key, m, v, len(j))
                        D.setdefault((r, v, m, name), []).append(dict(
                            i=j, p=p, u=u, y=Y[v][j], who=code[j], thr=np.full(len(j), thr),
                            **{f"q_{n}": np.full(len(j), x) for n, x in q.items()}))
    D = {k: {n: np.concatenate([x[n] for x in v]) for n in v[0]} for k, v in D.items()}
    people = np.unique(code)
    B = np.random.default_rng(0).integers(0, len(people), (a.boot, len(people)))

    def lab(d, k=True):
        k = np.isfinite(d["y"]) & k
        return {n: x[k] for n, x in d.items()}

    def interval(d, q="own"):
        e, h = np.abs(d["p"] - d["y"]), d[f"q_{q}"] * d["u"]
        return (e <= h).mean(), 2 * h.mean(), (2 * h + 2 / ALPHA * np.maximum(e - h, 0)).mean()

    def boot(x, who):
        """Mean and 95 % participant-bootstrap interval of a per-window quantity."""
        S = np.array([[x[who == c].sum(), (who == c).sum()] for c in people])
        b = S[B].sum(1)
        return [x.mean(), *np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5])]

    for sub in ("all", "best"):
        for (r, v, m, name), d in D.items():
            if name != "test":
                continue
            d = lab(d, best[d["i"]] if sub == "best" else True)
            e = np.abs(d["p"] - d["y"])
            c, w, wk = interval(d)
            per = [interval({n: x[d["who"] == s] for n, x in d.items()}) for s in np.unique(d["who"])]
            pc, pw = np.array([x[0] for x in per]), np.array([x[1] for x in per])
            o = np.argsort(d["u"], kind="stable")
            R[f"{sub}|{r}|{v}|{m}"] = dict(
                n=len(e), mae=e.mean(), cover=c, width=w, winkler=wk,
                raw=(e <= 1.96 * d["u"]).mean() if m in ("ens", "mc", "der") else None,
                rho=None if m in ("mean", "median") else spearmanr(d["u"], e)[0],
                reject=None if m in ("mean", "median") else {x: e[o[:round(len(e) * (1 - x / 100))]].mean() for x in REJECT},
                cover_equal=interval(d, "equal")[0], cover_first=interval(d, "first")[0], cover_second=interval(d, "second")[0],
                person_mean=pc.mean(), person_sd=pc.std(ddof=1), person_min=pc.min(), person_below90=int((pc < 0.90).sum()),
                width_min=pw.min(), width_max=pw.max(), persons=len(pc))
    for r in RADAR_LIST:
        T = {m: lab(D[r, "rr", m, "test"]) for m in METH}
        E, who = {m: np.abs(T[m]["p"] - T[m]["y"]) for m in METH}, T["ens"]["who"]
        assert all((T[m]["i"] == T["ens"]["i"]).all() for m in METH)
        for x, z in (("cls", "ens"), ("ens", "median"), ("cls", "median"), ("ens", "mean"), ("cls", "mean")):
            R[f"paired|{r}|{x}-{z}"] = boot(E[x] - E[z], who)
        w = {m: 2 * T[m]["q_own"] * T[m]["u"] for m in ("cls", "ens")}
        R[f"paired_width|{r}"] = boot(w["cls"] - w["ens"], who)
        R[f"paired_cover|{r}"] = boot((2 * E["cls"] <= w["cls"]).astype(float) - (2 * E["ens"] <= w["ens"]), who)
        idx, dr, d8 = [np.flatnonzero(who == c) for c in people], [], []
        for b in B[:300]:
            j = np.concatenate([idx[c] for c in b])
            t = {m: (spearmanr(T[m]["u"][j], E[m][j])[0],
                     E[m][j][np.argsort(T[m]["u"][j], kind="stable")[:round(.8 * len(j))]].mean()) for m in ("cls", "ens")}
            dr.append(t["cls"][0] - t["ens"][0])
            d8.append(t["cls"][1] - t["ens"][1])
        def iscore(m):
            h = T[m]["q_own"] * T[m]["u"]
            return 2 * h + 2 / ALPHA * np.maximum(E[m] - h, 0)

        for x, z in (("ens", "median"), ("cls", "median"), ("cls", "ens")):  # interval score, lower is better
            R[f"paired_winkler|{r}|{x}-{z}"] = boot(iscore(x) - iscore(z), who)
        # SQI rules on the clean SNR of all windows. "val": the two validation participants of the fold (used now);
        # "other": every participant not tested in the fold, i.e. training and validation (R1, Tables S32 and S36)
        for rule in ("val", "other"):
            low, high, none, hit = [], [], [], {g: [] for g in SEVERE}
            keep, err2, alone = [], [], []
            for f in FOLDS:
                q = Q[r, f]
                ref = q["val"] if rule == "val" else np.concatenate([Q[r, g]["test"] for g in FOLDS if g != f])
                lo, hi, mid = np.percentile(ref, [2.5, 97.5, 50])
                low.append(q["test"] < lo)
                high.append(q["test"] > hi)
                for g in SEVERE:
                    hit[g].append(np.c_[q[g] < lo, q[g] > hi])
                k = q["test"] >= mid
                keep.append(k)
                y = Y["rr"][q["i"]]
                err2.append((np.abs(q["p"] - y) <= 2)[k & np.isfinite(y)])
                rec = M["rec"][q["i"]]
                alone.append([not k[rec == c].any() for c in np.unique(rec)])
            cat = lambda x: float(np.concatenate(x).mean())
            R[f"twosided|{r}|{rule}"] = dict(false_low=cat(low), false_high=cat(high),
                                             **{g: np.concatenate(h).mean(0).tolist() for g, h in hit.items()})
            R[f"withhold|{r}|{rule}"] = dict(kept=cat(keep), within2=cat(err2), no_output=cat(alone))
        z = {m: R[f"all|{r}|rr|{m}"] for m in ("cls", "ens")}
        R[f"paired_rho|{r}"] = [z["cls"]["rho"] - z["ens"]["rho"], *np.percentile(dr, [2.5, 97.5])]
        R[f"paired_mae80|{r}"] = [z["cls"]["reject"][20] - z["ens"]["reject"][20], *np.percentile(d8, [2.5, 97.5])]
        for m in ("ens", "mc", "der", "cls"):
            t = D[r, "rr", m, "test"]
            clean = {n: x[best[t["i"]]] for n, x in t.items()}
            cl = lab(clean)
            for g, l in list(SEVERE.items()) + [("clean", "")]:
                full = clean if g == "clean" else D.get((r, "rr", m, f"{g}:{l}"))
                if full is None:
                    continue
                d = lab(full)
                e, keep = np.abs(d["p"] - d["y"]), d["u"] <= d["thr"]
                ec = np.abs(cl["p"] - cl["y"])
                U, A = (d["u"], e) if g == "clean" else (np.r_[d["u"], cl["u"]], np.r_[e, ec])
                if g != "clean" and keep.any():                               # kept output against the constant, same windows
                    c = lab(D[r, "rr", "mean", f"{g}:{l}"])
                    ce = np.abs(c["p"] - c["y"])[keep]
                    R[f"kept_const|{r}|{m}|{g}"] = dict(const=ce.mean(), diff=boot(e[keep] - ce, d["who"][keep]))
                R[f"severe|{r}|{m}|{g}"] = dict(
                    mae=e.mean(), cover=interval(d)[0], corr=None if g == "clean" else auroc(full["u"], clean["u"]),
                    err=auroc(U[A > 2], U[A <= 2]), kept=keep.mean(), mae_kept=e[keep].mean() if keep.any() else None,
                    mae_at80=e[np.argsort(d["u"], kind="stable")[:round(.8 * len(e))]].mean())
    f = a.out or os.path.join(a.runs, "summary", "paper_numbers.json")
    os.makedirs(os.path.dirname(f), exist_ok=True)
    fix = lambda x: None if isinstance(x, (float, np.floating)) and not np.isfinite(x) else float(x) \
        if isinstance(x, np.floating) else {str(k): fix(i) for k, i in x.items()} if isinstance(x, dict) else \
        [fix(i) for i in x] if isinstance(x, (list, tuple)) else x
    json.dump(fix(R), open(f, "w"), indent=1)
    print("written", f, len(R))


if __name__ == "__main__":
    main()
