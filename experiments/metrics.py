"""Step 4 (CPU, after run_all.py): every loss and metric as CSV files in results/networks/summary/. Reads the logs and
pred.npz only, so it can be repeated at any time; runs that are not finished are left out and listed.
  epochs.csv          epoch logs of all networks (loss, NLL, MAE, RMSE, bias, raw coverage on train and validation)
  steps.csv           batch logs of all networks (loss of every batch)
  windows.csv         the 10,089 windows: participant code, recording number, condition, labels, role in every fold; the
                      row number is the index stored in pred.npz (idx|val, idx|test, idx|best)
  metrics_fold.csv    one row per augmentation, radar, fold, set, method and vital sign
  metrics_pooled.csv  the same with the test windows of the five folds pooled (radars with all five folds only)
  metrics_person.csv  clean test windows per participant (S01..S17)
Sets: val, test (clean, all conditions), best (clean, best case), noise:<degradation>:<level> (best case).
Rules come from the fold's own validation participants only: qhat (conformal, alpha = 0.05) from their labelled clean
windows, and the alert threshold (95th percentile of the uncertainty) from their labelled clean best-case windows.
    python experiments/metrics.py [--runs DIR] [--out DIR]
"""
import argparse
import csv
import os

import numpy as np
from scipy.special import gammaln, logsumexp
from scipy.stats import rankdata, spearmanr

from common import FOLDS, OUT, RADAR_LIST, meta

TOL = {"rr": 2.0, "hr": 5.0}                                                  # br/min, bpm
COLUMNS = ("t0", "condition", "distance", "angle", "activity", "best_case", "fold", "rr", "hr", "rr_depth", "rr_ppg")
METHODS = ("ens", "mc", "der", "cls", "mean", "median")


def qhat(score, alpha=0.05):
    s = np.sort(score)
    return s[min(int(np.ceil((len(s) + 1) * (1 - alpha))), len(s)) - 1]


def auroc(pos, neg):
    if not len(pos) or not len(neg):
        return np.nan
    r = rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def output(Z, name, meth, v, n):
    """(prediction, uncertainty, aleatoric, epistemic); the classical uncertainty is 1/SNR, that of a constant is 1."""
    none = np.full(n, np.nan)
    if meth in ("mean", "median"):
        return np.full(n, float(Z[f"const|{v}|{meth}"])), np.ones(n), none, none
    if meth == "cls":
        return (Z[f"{name}|cls|rr|pred"].astype(float), 1 / Z[f"{name}|cls|rr|snr"].astype(float), none, none)
    p, a, e = (Z[f"{name}|{meth}|{v}|{k}"].astype(float) for k in ("pred", "ale", "epi"))
    return p, np.hypot(a, e), a, e


def nll(Z, name, meth, v, y):
    """Negative log-likelihood per window of the predictive distribution: Laplace mixture (ens, mc), Student-t (der)."""
    key = f"raw|{name}|{meth}|{v}"
    if key not in Z:
        return np.full(len(y), np.nan)
    if meth == "der":
        g, nu, al, be = Z[key].astype(float)
        om = 2 * be * (1 + nu)
        return 0.5 * np.log(np.pi / nu) - al * np.log(om) + (al + 0.5) * np.log(nu * (y - g) ** 2 + om) \
            + gammaln(al) - gammaln(al + 0.5)
    mu, b = Z[key].astype(float)
    return np.log(len(mu)) - logsumexp(-np.abs(y - mu) / b - np.log(2 * b), axis=0)


def score(d, v, meth, clean=None, full=None):
    """d: columns y, pred, unc, ale, epi, q, thr of labelled windows; clean: the same for the
    clean best-case ones. auroc_error pools clean and degraded windows, as in Table VII; auroc_error_set does not.
    full: uncertainty of all degraded and all clean best-case windows, labelled or not, for auroc_corruption."""
    e = d["pred"] - d["y"]
    a, half = np.abs(e), d["q"] * d["unc"]
    o = np.sort(a[np.argsort(d["unc"], kind="stable")][:max(1, int(round(0.8 * len(a))))])
    both = [np.concatenate([x, z]) for x, z in ((d["unc"], clean["unc"]), (a, np.abs(clean["pred"] - clean["y"])))] \
        if clean else (d["unc"], a)
    const, net = meth in ("mean", "median"), meth in ("ens", "mc", "der")
    keep = d["unc"] <= d["thr"]
    r = dict(n=len(a), mae=a.mean(), rmse=np.sqrt((e ** 2).mean()), bias=e.mean(), nll=d["nll"].mean(),
             within_tol=(a <= TOL[v]).mean(),
             cover_conf=(a <= half).mean(), width_conf=2 * half.mean(),
             cover_raw=(a <= 1.96 * d["unc"]).mean() if net else np.nan,
             width_raw=2 * 1.96 * d["unc"].mean() if net else np.nan,
             ale=d["ale"].mean(), epi=d["epi"].mean(), unc=d["unc"].mean(),
             spearman=np.nan if const or len(a) < 3 else spearmanr(d["unc"], a)[0],
             mae_at80=np.nan if const else o.mean(),
             auroc_error=np.nan if const else auroc(both[0][both[1] > TOL[v]], both[0][both[1] <= TOL[v]]),
             auroc_error_set=np.nan if const else auroc(d["unc"][a > TOL[v]], d["unc"][a <= TOL[v]]),
             auroc_corruption=np.nan if const or full is None else auroc(*full),
             kept=np.nan if const else keep.mean(), mae_kept=a[keep].mean() if keep.any() and not const else np.nan)
    return r


def write(rows, path):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(keys)
        for r in rows:
            x = [r.get(k) for k in keys]
            w.writerow(["" if i is None or (isinstance(i, (float, np.floating)) and not np.isfinite(i))
                        else f"{i:.6g}" if isinstance(i, (float, np.floating)) else i for i in x])
    print(f"{os.path.basename(path)}: {len(rows)} rows", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=OUT)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    out = a.out or os.path.join(a.runs, "summary")
    os.makedirs(out, exist_ok=True)
    M = meta()
    Y, code, best = {v: M[v].astype(float) for v in ("rr", "hr")}, M["code"], M["best_case"]
    rec = np.unique(M["rec"], return_inverse=True)[1]
    role = np.array(["train", "val", "test"])[M["split"]]
    write([dict(window=i, person=code[i], recording=int(rec[i]), **{k: M[k][i] for k in COLUMNS},
                **{f"fold{f}": role[i, f] for f in FOLDS}) for i in range(len(code))], os.path.join(out, "windows.csv"))
    logs, steps, fold_rows, pooled, person, missing = [], [], [], [], [], []
    for aug in ("none", "noise"):
        for radar in RADAR_LIST:
            pool, whole = {}, {}
            for f in FOLDS:
                d = os.path.join(a.runs, aug, f"{radar}_f{f}")
                for kind in ("ens", "der"):
                    for rows, what in ((logs, "epochs"), (steps, "steps")):
                        p = os.path.join(d, f"{kind}_{what}.csv")
                        if os.path.exists(p):
                            with open(p) as fh:
                                rows += [dict(aug=aug, radar=radar, fold=f, kind=kind, **r) for r in csv.DictReader(fh)]
                if not os.path.exists(os.path.join(d, "pred.npz")):
                    missing.append(f"{aug}/{radar}_f{f}")
                    continue
                Z = dict(np.load(os.path.join(d, "pred.npz"), allow_pickle=True))
                in_best = np.isin(Z["idx|test"], Z["idx|best"])
                noises = list(dict.fromkeys(k.split("|")[0] for k in Z if k.startswith("noise:")))
                for v in ("rr", "hr"):
                    for meth in METHODS:
                        if meth == "cls" and (v == "hr" or "test|cls|rr|pred" not in Z):
                            continue
                        if f"const|{v}|{meth}" not in Z and meth in ("mean", "median"):
                            continue
                        i = Z["idx|val"]
                        p, u, _, _ = output(Z, "val", meth, v, len(i))
                        k = np.isfinite(Y[v][i])
                        q, thr = qhat(np.abs(p - Y[v][i])[k] / u[k]), np.quantile(u[k & best[i]], 0.95)
                        clean = None
                        for name in ["val", "test", "best"] + noises:
                            i = Z["idx|test" if name == "best" else f"idx|{name}" if name in ("val", "test")
                                  else "idx|best"]
                            c = output(Z, "test" if name == "best" else name, meth, v, len(i))
                            k = np.isfinite(Y[v][i]) & (in_best if name == "best" else True)
                            w = dict(y=Y[v][i][k], q=np.full(k.sum(), q), thr=np.full(k.sum(), thr),
                                     nll=nll(Z, "test" if name == "best" else name, meth, v, Y[v][i])[k],
                                     who=code[i][k], **{n: x[k] for n, x in zip(("pred", "unc", "ale", "epi"), c)})
                            u_all = c[1][in_best] if name == "best" else c[1]
                            if name == "best":
                                clean, u_clean = w, u_all
                            tag = dict(aug=aug, radar=radar, fold=f, set=name, method=meth, vital=v)
                            fold_rows.append(dict(tag, **score(w, v, meth, *((clean, (u_all, u_clean)) if name in noises
                                                                        else ())),
                                                  qhat=q, alert_threshold=thr))
                            if name != "val":
                                pool.setdefault((v, meth, name), []).append(w)
                                whole.setdefault((v, meth, name), []).append(u_all)
                            if name == "test":
                                for s in np.unique(w["who"]):
                                    j = w["who"] == s
                                    person.append(dict(tag, person=s,
                                                       **score({n: x[j] for n, x in w.items()}, v, meth)))
            for (v, meth, name), parts in pool.items():
                if len(parts) < len(FOLDS):
                    continue
                w = {n: np.concatenate([x[n] for x in parts]) for n in parts[0]}
                clean = {n: np.concatenate([x[n] for x in pool[v, meth, "best"]]) for n in w} \
                    if name.startswith("noise:") else None
                full = [np.concatenate(whole[v, meth, n]) for n in (name, "best")] if clean else None
                pooled.append(dict(aug=aug, radar=radar, set=name, method=meth, vital=v,
                                   **score(w, v, meth, clean, full)))
    for rows, name in ((logs, "epochs"), (steps, "steps"), (fold_rows, "metrics_fold"), (pooled, "metrics_pooled"),
                       (person, "metrics_person")):
        if rows:
            write(rows, os.path.join(out, f"{name}.csv"))
    print("runs without predictions:", ", ".join(missing) or "none", flush=True)


if __name__ == "__main__":
    main()
