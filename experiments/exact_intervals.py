"""Raw 95 % intervals from the exact predictive distributions of the saved models (RR, clean test windows): Laplace
mixture (ens, mc) and Student-t (der), against the 1.96-sigma approximation. CPU, seconds.
    python experiments/exact_intervals.py   -> results/networks/summary/exact_intervals.json
"""
import json
import os

import numpy as np
from scipy.stats import t as student

from common import FOLDS, OUT, RADAR_LIST, meta


def mixture_quantile(mu, b, p):
    lo, hi = (mu - 40 * b).min(0), (mu + 40 * b).max(0)
    for _ in range(60):
        x = (lo + hi) / 2
        z = (x - mu) / b
        F = np.where(z < 0, 0.5 * np.exp(np.minimum(z, 0)), 1 - 0.5 * np.exp(-np.maximum(z, 0))).mean(0)
        lo, hi = np.where(F < p, x, lo), np.where(F < p, hi, x)
    return (lo + hi) / 2


def main():
    y_all, R = meta()["rr"].astype(float), {}
    for r in RADAR_LIST:
        for m in ("ens", "mc", "der"):
            A = []
            for f in FOLDS:
                Z = np.load(os.path.join(OUT, "none", f"{r}_f{f}", "pred.npz"))
                y = y_all[Z["idx|test"]]
                k, raw = np.isfinite(y), Z[f"raw|test|{m}|rr"].astype(float)
                p = Z[f"test|{m}|rr|pred"].astype(float)
                s = np.hypot(Z[f"test|{m}|rr|ale"].astype(float), Z[f"test|{m}|rr|epi"].astype(float))
                if m == "der":
                    g, nu, al, be = raw
                    h = student.ppf(0.975, 2 * al) * np.sqrt(be * (1 + nu) / (nu * al))
                    lo, hi = g - h, g + h
                else:
                    lo, hi = (mixture_quantile(*raw, q) for q in (0.025, 0.975))
                A.append(np.array([(y >= lo) & (y <= hi), hi - lo, np.abs(y - p) <= 1.96 * s, 3.92 * s])[:, k])
            A = np.concatenate(A, 1)
            R[f"{r}|{m}"] = dict(n=A.shape[1], cover_exact=A[0].mean(), width_exact=A[1].mean(), cover_gauss=A[2].mean(),
                                 width_gauss=A[3].mean())
            print(r, m, {a: round(float(b), 3) for a, b in R[f"{r}|{m}"].items()})
    json.dump(R, open(os.path.join(OUT, "summary", "exact_intervals.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
