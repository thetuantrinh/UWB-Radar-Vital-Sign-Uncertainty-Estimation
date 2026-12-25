"""Which radar property explains the radar-specific sensitivity? (supplement, Table tab:mech, r5_mech.tex), CPU.
    python experiments/mechanism.py --out DIR --run novelda|umain [--column native thermal10 thermal5 clutter16] [--draw K]
    python experiments/mechanism.py --out DIR --run snr          # native SNR and clutter ratio per radar (Table tab:native, top)
    python experiments/mechanism.py --out DIR --table
Each --run call writes one JSON file per column (about 45 s per column and draw); run at most one process per CPU core.
--table joins them: draw 0 is the table, the other draws give the spread. The seed of every degradation is that of the survey,
crc32("name|level|fold"). The seed of the noise that is added first was not documented; here it is the survey seed of that
noise too (a separate generator). Draws K > 0 append "|K" to both seeds.
Rewritten on 25 Dec 2026; the original script is lost.
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
from scipy.stats import spearmanr

from common import RADAR_LIST, ROOT, seed_of
from radarnoise.constants import FS_OUT, RADARS
from radarnoise.demod import demodulate
from radarnoise.estimators import RR_BAND, band_peak, bp_weight, spectrum
from radarnoise.noise import apply

ROWS = [(None, 0, "none"), ("vibration_rr", .3, r"vibration 0.3\,mm"), ("vibration_rr", 1, r"vibration 1\,mm"),
        ("body_motion", 2, r"body motion 2\,mm"), ("gain_drift", .2, "gain drift 0.2"), ("phase_noise", .3, "phase drift 0.3")]
PRE = {"native": None, "thermal10": ("thermal", 10), "thermal5": ("thermal", 5), "clutter16": ("static_clutter", 16),
       "clutter20": ("static_clutter", 20)}
LOW = [("thermal", 0, r"thermal 0\,dB"), ("gain_drift", .2, "gain drift 0.2"), ("phase_noise", .3, "phase drift 0.3"),
       ("vibration_rr", 1, r"vibration 1\,mm"), ("body_motion", 2, r"body motion 2\,mm")]


class Radar:
    def __init__(self, radar, draw=0):
        Z = np.load(f"{ROOT}/data/{radar}_w40_s2_best.npz", allow_pickle=True)
        self.radar, self.draw, self.z, self.y, self.fold = radar, draw, torch.as_tensor(Z["iq"]), Z["rr"], Z["fold"]
        self.k0 = torch.as_tensor(Z["chest_k"].astype(np.int64))
        self.ok = np.flatnonzero(np.isfinite(self.y))

    def degrade(self, x, name, level):
        x = x.clone()
        for k in range(5):
            j = np.flatnonzero(self.fold == k)
            s = seed_of(name, level, k, *([self.draw] if self.draw else []))
            x[j] = apply(name, x[j], level, torch.Generator().manual_seed(s),
                         dict(k0=self.k0[j], lam=RADARS[self.radar]["wavelength_m"], fs=FS_OUT))
        return x

    def error(self, x):
        """absolute RR error (br/min) of the best-SNR-bin estimator on the labelled windows"""
        x, o = x[self.ok], []
        for s in range(0, len(x), 128):
            d = torch.nan_to_num(demodulate(self.radar, x[s:s + 128]).float(), 0.0)
            S, f = spectrum(d, FS_OUT)
            pk, snr = band_peak(S * bp_weight(f, *RR_BAND), f, *RR_BAND)
            o.append(60 * pk[torch.arange(len(d)), snr.argmax(-1)])
        return np.abs(torch.cat(o).numpy() - self.y[self.ok])

    def properties(self, x):
        return properties(x[torch.arange(len(x)), self.k0])


def properties(u):
    """chest-bin signal u (windows, samples): |mean| / RMS of the dynamic part, and dynamic power over the 5-9.5-Hz floor (dB)"""
    m = u.mean(-1)
    d = u - m[:, None]
    P = d.abs().pow(2).mean(-1)
    F = torch.fft.fft(d).abs().pow(2) / d.shape[-1] ** 2                                   # sums to P
    f = torch.fft.fftfreq(d.shape[-1], 1 / FS_OUT).abs()
    floor = F[:, (f >= 5) & (f <= 9.5)].mean(-1) * d.shape[-1]
    return (m.abs() / P.sqrt()).numpy(), (10 * torch.log10((P - floor).clamp(min=1e-3 * P) / floor)).numpy()


def proxy(u):
    """SNR of each window for the correlations: dynamic power over the 5-9.5-Hz floor of the Hann-windowed spectrum. The window
    was not documented; it was inferred from the published correlations (all ten within 0.02)."""
    d = u - u.mean(-1, keepdim=True)
    F = torch.fft.fft(d * torch.hann_window(d.shape[-1], periodic=False)).abs().pow(2)
    f = torch.fft.fftfreq(d.shape[-1], 1 / FS_OUT).abs()
    return (d.abs().pow(2).mean(-1) / F[:, (f >= 5) & (f <= 9.5)].mean(-1)).numpy()


def run(a):
    if a.run == "snr":
        for r in a.radar:
            Z = np.load(f"{ROOT}/data/{r}_w40_s2.npz", allow_pickle=True)
            u = torch.as_tensor(Z["iq"][np.arange(len(Z["chest_k"])), Z["chest_k"].astype(int)])
            c, s = properties(u)
            w = {"0.5 m, all windows": Z["distance"] == .5, "1.5 m, all windows": Z["distance"] == 1.5, "best case": Z["best_case"].astype(bool)}
            o = {k: dict(snr=float(np.median(s[i])), snr_p10=float(np.percentile(s[i], 10)), clutter=float(np.median(c[i]))) for k, i in w.items()}
            json.dump(o, open(f"{a.out}/snr_{r}.json", "w"), indent=1)
            for k, v in o.items():
                print(f"{r:8s} {k:20s} SNR median {v['snr']:.1f} dB, 10th percentile {v['snr_p10']:.1f}; |c|/sqrt(P) {v['clutter']:.2f}", flush=True)
        return
    R = Radar(a.run, a.draw)
    for col in a.column:
        x = R.z if PRE[col] is None else R.degrade(R.z, *PRE[col])
        c, s = R.properties(x)
        q = proxy(x[torch.arange(len(x)), R.k0])
        o = dict(clutter=float(np.median(c)), snr=float(np.median(s)), mae={}, rho={})
        if col != "clutter20":
            e0 = R.error(x)
            for n, l, t in ROWS:
                e = e0 if n is None else R.error(R.degrade(x, n, l))
                o["mae"][t] = float(e.mean())
                if col == "native" and n and (n, l) in [w[:2] for w in LOW]:
                    o["rho"][n] = [float(spearmanr(e - e0, v[R.ok])[0]) for v in (np.log(c), q)]
            if col == "native":
                e = R.error(R.degrade(x, "thermal", 0))
                o["rho"]["thermal"] = [float(spearmanr(e - e0, v[R.ok])[0]) for v in (np.log(c), q)]
        json.dump(o, open(f"{a.out}/mech_{a.run}_{col}_{a.draw}.json", "w"), indent=1)
        print(a.run, col, "draw", a.draw, json.dumps(o), flush=True)


def table(a):
    J = {os.path.basename(p)[5:-5]: json.load(open(p)) for p in glob.glob(f"{a.out}/mech_*_*_*.json")}
    cols = [("novelda", c) for c in ("native", "thermal10", "thermal5", "clutter16")] + [("umain", "native")]
    L = []
    for *_, t in ROWS:
        L.append(t + "".join(f" & {J[f'{r}_{c}_0']['mae'][t]:.2f}" for r, c in cols) + r" \\")
    L.append("")
    for n, _, t in LOW:
        L.append(t + "".join(f" & {v:+.2f}" for r in ("novelda", "umain") for v in J[f"{r}_native_0"]["rho"][n]) + r" \\")
    open(f"{a.out}/mech.tex", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    for r, c in cols:
        D = [v for k, v in J.items() if k.rsplit("_", 1)[0] == f"{r}_{c}"]
        print(f"\n{r} {c}: {len(D)} draws, median clutter ratio {D[0]['clutter']:.1f}; minimum to maximum over the draws")
        for *_, t in ROWS:
            v = [d["mae"][t] for d in D]
            print(f"   {t:22s} {min(v):.2f} to {max(v):.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", choices=["novelda", "umain", "snr"])
    ap.add_argument("--radar", nargs="+", default=RADAR_LIST, help="for --run snr (Table tab:native, top)")
    ap.add_argument("--column", nargs="+", default=["native"], choices=list(PRE))
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(a.out, exist_ok=True)
    table(a) if a.table else run(a)
