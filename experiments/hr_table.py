"""Heart-rate table of the paper (Table III, tab:hr), rebuilt from the saved spectra and predictions (CPU, about 20 s).
    python experiments/hr_table.py --out DIR [--draws 12]
Writes DIR/hr_table.json (all values) and DIR/hr_table.tex (table body). No participant names are written.
Rewritten on 25 Dec 2026; the original script is lost. Not documented, and therefore inferred from the published values:
  grid of the nested rule   h in {2, 3, 4, 6, 8, 10, 12} bpm, T in {50, 55, 60, 65, 70} bpm, lowest MAE on the fold's
                            training + validation participants (the grid of all integers h is reported next to it)
  controls                  h and T chosen again for each control; random draws of the control recordings (seed 0)
  mean of 3 enrolments      3 other recordings of the person without replacement, RandomState(0)
"""
import argparse
import json
import os
from math import comb

import numpy as np

from common import ROOT
from radarnoise.cardiac import fit_gate, peak_q

HS, TS = (2, 3, 4, 6, 8, 10, 12), (50, 55, 60, 65, 70)


class HR:
    def __init__(self):
        Z = np.load(f"{ROOT}/data/hr_best_w40_s2.npz", allow_pickle=True)
        self.y, self.split, self.fold = Z["hr"], Z["split"], Z["fold"]
        self.s = np.unique(Z["subject"], return_inverse=True)[1]                          # participants as 0..16
        rec, self.first, self.inv = np.unique(Z["rec"], return_index=True, return_inverse=True)
        self.n = np.bincount(self.inv)
        self.fb = 60 * Z["fb"]
        mean = lambda S: np.stack([S[self.inv == i].astype(np.float32).mean(0) for i in range(len(rec))])
        self.S4, self.S6 = mean(Z["fused|p4h"]), mean(Z["fused|p6"])                      # recording-mean spectra
        self.window = Z["hr_fused_p6"]
        self.ys, self.ss = self.y[self.first], self.s[self.first]                         # label of the first window
        self.E = self.others(0, 1)
        assert np.allclose(self.E[self.inv], Z["hr_enrol"])                               # same draw as the released file

    def others(self, seed, k):
        """mean label of the first window of k other recordings of the person, one value per recording"""
        g, out = np.random.RandomState(seed), np.zeros(len(self.ss))
        for p in np.unique(self.ss):
            ix = np.flatnonzero(self.ss == p)
            for q in ix:
                c = [j for j in ix if j != q]
                out[q] = self.ys[g.choice(c)] if k == 1 else self.ys[g.choice(c, min(k, len(c)), replace=False)].mean()
        return out

    def draw(self, seed, own):
        """index of a random other recording: of the same person (own) or of another person"""
        g = np.random.RandomState(seed)
        return np.array([g.choice([j for j in np.flatnonzero((self.ss == p) == own) if j != i]) for i, p in enumerate(self.ss)])

    def constant(self):
        c = np.zeros(len(self.y))
        for k in range(5):
            c[self.fold == k] = self.y[self.split[:, k] == 0].mean()
        return c

    def gated(self):
        c, out, low = self.constant(), np.zeros(len(self.y)), np.zeros(len(self.y), bool)
        hr, q = (v[self.inv] for v in peak_q(self.S6, self.fb))
        for k in range(5):
            tr, te = self.split[:, k] < 2, self.split[:, k] == 2
            t = fit_gate(hr[tr], q[tr], self.y[tr], c[te][0])
            out[te], low[te] = np.where(q[te] >= t, hr[te], c[te]), q[te] < t
        return out, low.mean()

    def peaks(self, S, E, h):
        return self.fb[(S * (np.abs(self.fb[None] - E[:, None]) <= h)).argmax(1)]

    def nested(self, E, S4, S6, hs=HS, Ts=TS):
        """rule (eq. enrol) with h and T chosen per fold; one value per window, and the choices"""
        P = {(h, T): np.where(E < T, a, b)[self.inv] for h in hs for a, b in [(self.peaks(S4, E, h), self.peaks(S6, E, h))]
             for T in Ts}
        out, pick = np.zeros(len(self.y)), []
        for k in range(5):
            tr, te = self.split[:, k] < 2, self.split[:, k] == 2
            pick.append(min(P, key=lambda c: (np.abs(P[c] - self.y)[tr].mean().round(6), c[1], c[0])))
            out[te] = P[pick[-1]][te]
        return out, pick

    def shrunk(self, E):
        out = np.zeros(len(self.y))
        for k in range(5):
            tr, te, W = self.split[:, k] < 2, self.split[:, k] == 2, np.linspace(0, 1, 101)
            e, m = E[self.inv], self.y[tr].mean()
            w = W[np.argmin([np.abs(w * e[tr] + (1 - w) * m - self.y[tr]).mean() for w in W])]
            out[te] = w * e[te] + (1 - w) * m
        return out

    def net(self, tag):
        out = np.full(len(self.y), np.nan)
        for k in range(5):
            z = np.load(f"{ROOT}/results/hr_networks/{tag}_f{k}/preds.npz")
            out[z["index"]] = z["pred"]
        return out

    def score(self, p, ref=None, B=1000):
        p, e, G = np.asarray(p, float), np.abs(p - self.y), range(self.s.max() + 1)
        ns = np.bincount(self.s)
        I = np.random.RandomState(0).randint(0, len(ns), (B, len(ns)))                   # subject bootstrap
        ci = lambda v: np.percentile(np.bincount(self.s, v)[I].sum(1) / ns[I].sum(1), [2.5, 97.5]).tolist()
        o = dict(mae=e.mean(), ci=ci(e), le5=100 * (e <= 5).mean())
        if np.ptp(p) > 0 and all(np.ptp(p[self.s == i]) > 0 for i in G):
            o.update(r=np.corrcoef(p, self.y)[0, 1], r_within=np.median([np.corrcoef(p[self.s == i], self.y[self.s == i])[0, 1] for i in G]))
        if ref is not None:
            d = e - np.abs(ref - self.y)
            b = int(sum(d[self.s == i].mean() < 0 for i in G))
            m = max(b, len(ns) - b)
            o.update(diff=d.mean(), diff_ci=ci(d), better=b, p_sign=min(1, 2 * sum(comb(len(ns), i) for i in range(m, len(ns) + 1)) / 2 ** len(ns)))
        return {k: v if isinstance(v, (list, int)) else float(v) for k, v in o.items()}


    def agreement(self, p, B=1000):
        """row of the agreement table (tab:loa): one mean difference per recording, bias and 95 % limits (mean +- 1.96 SD)"""
        d, m, q = (np.bincount(self.inv, v) / self.n for v in (p - self.y, p, self.y))
        G, g = [d[self.ss == i] for i in np.unique(self.ss)], np.random.RandomState(0)
        f = lambda v: np.array([v.mean(), v.mean() - 1.96 * v.std(ddof=1), v.mean() + 1.96 * v.std(ddof=1)])
        ci = np.percentile([f(np.concatenate([G[i] for i in g.randint(0, len(G), len(G))])) for _ in range(B)], [2.5, 97.5], 0).T
        ccc = 2 * np.cov(m, q, bias=True)[0, 1] / (m.var() + q.var() + (m.mean() - q.mean()) ** 2)
        return dict(zip(("bias", "lower", "upper"), f(d).tolist()), bias_ci=ci[0].tolist(), lower_ci=ci[1].tolist(), upper_ci=ci[2].tolist(),
                    half_width=float(1.96 * d.std(ddof=1)), rec_within=float(100 * (np.abs(d) <= 5).mean()),
                    win_within=float(100 * (np.abs(p - self.y) <= 5).mean()), ccc=float(ccc))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--draws", type=int, default=12, help="draws for the spread of the rows with random recordings")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    H = HR()
    c, (g, share), en = H.constant(), H.gated(), H.E[H.inv]
    R = {"constant": H.score(c), "p6 window": H.score(H.window), "p6 rec + gate": {**H.score(g, c), "gated": float(100 * share)},
         "HRSpecNet": H.score(H.net("none")), "enrolment": {**H.score(en), "agreement": H.agreement(en)}, "HRSpecNet + prior": H.score(H.net("prior"))}
    p, pick = H.nested(H.E, H.S4, H.S6)
    R["rule nested"] = {**H.score(p, en), "chosen": pick, "agreement": H.agreement(p)}
    p, pick = H.nested(H.E, H.S4, H.S6, range(2, 13))
    R["rule nested, all integer h"] = {**H.score(p, en), "chosen": pick}
    p = np.where(H.E < 60, H.peaks(H.S4, H.E, 6), H.peaks(H.S6, H.E, 6))[H.inv]
    R["rule fixed (T 60, h 6)"] = {**H.score(p, en), "agreement": H.agreement(p)}
    R["control: shrunk to mean"] = H.score(H.shrunk(H.E))
    for name, own in (("control: another subject", False), ("control: another own recording", True)):
        v = [H.score(H.nested(H.E, H.S4[i], H.S6[i])[0]) for i in (H.draw(k, own) for k in range(a.draws))]
        R[name] = {**v[0], "draws": {k: [min(x[k] for x in v), max(x[k] for x in v)] for k in ("mae", "le5", "r", "r_within")}}
    v3, vr = [], []
    for k in range(a.draws):
        E3 = H.others(k, 3)
        v3.append(H.score(E3[H.inv]))
        vr.append(H.score(H.nested(E3, H.S4, H.S6)[0], E3[H.inv]))
    for name, v in (("mean of 3", v3), ("rule with mean of 3", vr)):
        R[name] = {**v[0], "draws": {k: [min(x[k] for x in v), max(x[k] for x in v)] for k in ("mae", "le5", "r", "r_within")}}
    R["oracle"] = H.score(np.load(f"{ROOT}/results/hr_person_select.npz", allow_pickle=True)["oracle"])
    json.dump(R, open(f"{a.out}/hr_table.json", "w"), indent=1)
    s2 = lambda x: f"{x:.2f}".replace("0.", ".", 1).replace("-", "$-$")
    ctl = [R[k] for k in R if k.startswith("control")]
    rng = lambda k, f: "--".join(sorted({f"{q(x[k] for x in ctl):{f}}" for q in (min, max)}))
    top = max(x["r"] for x in ctl), max(x["r_within"] for x in ctl)
    assert top[1] < 0
    T = []
    for name, k, ci, r in (("Constant (training mean)", "constant", 1, "--"), (r"Fused \texttt{p6}, window", "p6 window", 0, ""),
                           (r"Fused \texttt{p6}, rec.\ + gate$^\ddagger$", "p6 rec + gate", 1, ""), ("HRSpecNet (CNN)", "HRSpecNet", 0, ""),
                           ("Enrolment value$^*$", "enrolment", 1, 1), (r"\enspace controls$^{*\S}$", None, 0, 0),
                           ("HRSpecNet + prior$^*$", "HRSpecNet + prior", 0, ""), (r"Rule (\ref{eq:enrol}), nested$^*$", "rule nested", 1, 1),
                           ("Mean of 3 enrolments$^*$", "mean of 3", 0, 1), ("Rule with that mean$^*$", "rule with mean of 3", 0, 1),
                           (r"\emph{Oracle (invalid)$^\P$}", "oracle", 0, "")):
        if k is None:
            T.append(f"{name} & {rng('mae', '.2f')} & {rng('le5', '.0f')}\\,\\% & $\\leq${s2(top[0])}/$<$0 \\\\")
            continue
        x = R[k]
        T.append(f"{name} & {x['mae']:.2f}" + (" [{:.1f}, {:.1f}]".format(*x["ci"]) if ci else "") + f" & {x['le5']:.0f}\\,\\% & "
                 + (f"{s2(x['r'])}/{s2(x['r_within'])}" if r == 1 else r) + r" \\")
    open(f"{a.out}/hr_table.tex", "w").write("\n".join(T) + "\n")
    print("\n".join(T))


if __name__ == "__main__":
    main()
