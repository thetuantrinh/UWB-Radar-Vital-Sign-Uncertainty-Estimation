"""Step 3: predictions of one radar and fold, for the networks and the classical estimator on identical records.
Sets: validation and test participants (clean, all conditions); best-case test windows under all 77 degradation levels
plus body-only motion. Every degraded signal is generated once, with the seeds of the published classical survey
(radarnoise.survey), and is given to every method; the classical RR is checked against results/survey_<radar>_best.npz.
Output pred.npz: "<set>|<method>|<vital>|<pred|ale|epi>" as in runs_dualuq, plus the raw outputs
  raw|<set>|ens|<vital>  (2, 5, N)   member location mu and scale b
  raw|<set>|mc|<vital>   (2, T, N)   the same for each dropout pass
  raw|<set>|der|<vital>  (4, N)      gamma, nu, alpha, beta
  <set>|cls|rr|pred, <set>|cls|rr|snr   highest-SNR FFT estimate and its SNR (the quality index is 1/SNR)
    python experiments/evaluate.py --radar novelda --fold 0 [--aug noise]
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from common import CACHE, ROOT, VITALS, put, run_dir, seed_of
from common import meta as load_meta
from prepare import classical_rr
from radarnoise.constants import FS_OUT, RADARS
from radarnoise.demod import demodulate
from radarnoise.noise import NOISES, apply
from radarnoise.noise_v2 import body_motion_body
from radarnoise.uncertainty_model import RadarEvidentialNet, RadarUncertaintyNet


@torch.no_grad()
def networks(members, der, x, T):
    """{method: {vital: raw array}} for one batch of displacement windows."""
    f = lambda outs, v: torch.stack([torch.stack([o[f"{v}_{k}"].float() for o in outs]) for k in ("mu", "b")])
    r = {"ens": [m(x) for m in members]}
    m0 = members[0]                                                           # dropout on, batch norm frozen
    drops = [m for m in m0.modules() if isinstance(m, nn.Dropout)]
    for d in drops:
        d.train()
    r["mc"] = [m0(x) for _ in range(T)]
    for d in drops:
        d.eval()
    out = {k: {v: f(o, v).cpu().numpy() for v in VITALS} for k, o in r.items()}
    o = der(x)
    out["der"] = {v: torch.stack([o[f"{v}_{k}"].float() for k in ("gamma", "nu", "alpha", "beta")]).cpu().numpy()
                  for v in VITALS}
    return out


def summarize(meth, a):
    if meth == "der":
        g, nu, al, be = a.astype(np.float64)
        return g, np.sqrt(be / (al - 1)), np.sqrt(be / (nu * (al - 1)))
    mu, b = a.astype(np.float64)
    return mu.mean(0), np.sqrt((2 * b ** 2).mean(0)), mu.std(0, ddof=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--radar", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--aug", default="none", choices=["none", "noise"])
    ap.add_argument("--mc", type=int, default=20)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--smoke", action="store_true", help="test only: few windows and levels")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = run_dir(a.aug, a.radar, a.fold)
    final = os.path.join(out, "pred.npz")
    if os.path.exists(final):
        return print("exists, skipping", final)
    t0 = time.time()
    members = [RadarUncertaintyNet(k_bins=16, width=64, p_drop=0.2) for _ in range(5)]
    for m, s in zip(members, torch.load(os.path.join(out, "ens.pt"), map_location="cpu")):
        m.load_state_dict(s)
    der = RadarEvidentialNet(k_bins=16, width=64, p_drop=0.1)
    der.load_state_dict(torch.load(os.path.join(out, "der.pt"), map_location="cpu")[0])
    for m in members + [der]:
        m.to(dev).eval()

    M = load_meta()
    sp = M["split"][:, a.fold]
    A = np.load(os.path.join(CACHE, f"{a.radar}_aux.npz"))
    D = np.load(os.path.join(CACHE, f"{a.radar}_disp.npy"), mmap_mode="r")
    idx = {"val": np.flatnonzero(sp == 1), "test": np.flatnonzero(sp == 2)}
    best = idx["test"][M["best_case"][idx["test"]]]
    if a.smoke:
        idx, best, a.mc = {k: v[::60] for k, v in idx.items()}, best[:200], 2
    res = {"idx|val": idx["val"], "idx|test": idx["test"], "idx|best": best}
    for v in VITALS:
        y = M[v][sp == 0]
        res[f"const|{v}|mean"], res[f"const|{v}|median"] = np.float32(np.nanmean(y)), np.float32(np.nanmedian(y))

    def add(name, d, cls):
        torch.manual_seed(seed_of("mc", a.radar, a.fold, name))
        acc = {}
        for s in range(0, len(d), 256):
            for meth, r in networks(members, der, d[s:s + 256].to(dev), a.mc).items():
                for v in VITALS:
                    acc.setdefault((meth, v), []).append(r[v])
        for (meth, v), r in acc.items():
            r = np.concatenate(r, -1)
            res[f"raw|{name}|{meth}|{v}"] = r
            for k, x in zip(("pred", "ale", "epi"), summarize(meth, r)):
                res[f"{name}|{meth}|{v}|{k}"] = x.astype(np.float32)
        res[f"{name}|cls|rr|pred"], res[f"{name}|cls|rr|snr"] = cls

    for k, i in idx.items():
        add(k, torch.as_tensor(np.array(D[i])), (A["cls_rr"][i], A["cls_snr"][i]))
    pos = {int(i): p for p, i in enumerate(A["best_idx"])}
    z = torch.as_tensor(A["iq_best"][[pos[int(i)] for i in best]])
    R = RADARS[a.radar]
    ctx = dict(k0=torch.as_tensor(A["chest_k"][best].astype(np.int64)), lam=R["wavelength_m"], fs=FS_OUT)
    sets = [(n, lv) for n, s in NOISES.items() for lv in s["levels"]]
    sets += [("body_motion_body", lv) for lv in NOISES["body_motion"]["levels"]]
    if a.smoke:
        sets = [("thermal", -10), ("gain_drift", 0.5), ("vibration_rr", 3), ("body_motion_body", 5)]
    S = np.load(os.path.join(ROOT, "results", f"survey_{a.radar}_best.npz"), allow_pickle=True)
    s_cfg, s_est = S["configs"].tolist(), S["estimators"].tolist().index("rr_fft_snr")
    s_pos = {int(i): p for p, i in enumerate(S["index"])}
    s_sel = [s_pos[int(i)] for i in best]
    s_pred, worst = S["pred"][:, s_est], 0.0
    for n, lv in sets:
        g = torch.Generator().manual_seed(seed_of(n, lv, a.fold))            # CPU generator: same draw on any machine
        if n == "body_motion_body":
            c = dict(ctx, bin_m=R["bin_m"], migrate=a.radar != "fmcw", body_bins=1 if a.radar == "fmcw" else None)
            zn = body_motion_body(z, lv, g, c)
        else:
            zn = apply(n, z, lv, g, ctx)
        d = torch.nan_to_num(demodulate(a.radar, zn).float(), 0.0)
        cls = [t.numpy() for t in classical_rr(d)]
        if f"{n}|{lv}" in s_cfg:
            worst = max(worst, float(np.abs(cls[0] - s_pred[s_cfg.index(f"{n}|{lv}")][s_sel]).max()))
        add(f"noise:{n}:{lv}", d, cls)
    tmp = os.path.join(CACHE, f"pred_{a.aug}_{a.radar}_{a.fold}.npz")
    np.savez_compressed(tmp, **res)
    put(tmp, final)
    os.remove(tmp)
    info = dict(radar=a.radar, fold=a.fold, aug=a.aug, mc_passes=a.mc, sets=len(sets) + 2, device=str(dev),
                max_abs_diff_classical_vs_survey=worst, seconds=round(time.time() - t0, 1))
    json.dump(info, open(os.path.join(out, "eval.json"), "w"), indent=1)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
