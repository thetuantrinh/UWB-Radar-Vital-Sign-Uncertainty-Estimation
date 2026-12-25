"""Build the ready-to-train HR dataset with the best processing (radarnoise.cardiac) for all 10,089 windows:
    python -m scripts.build_hr_best [--device cuda]
Output data/hr_best_w40_s2.npz and data/splits.json, data/splits.csv (see README section 11).
"""
import argparse
import json

import numpy as np
import torch

from radarnoise.cardiac import chains, enrol_rule, enrol_values, fit_gate, peak_q, rec_mean
from radarnoise.data import split

RADARS = ["novelda", "umain", "fmcw"]
META = ["subject", "rec", "key", "t0", "condition", "activity", "distance", "angle", "repeat", "best_case", "fold",
        "hr", "rr", "rr_depth", "rr_ppg", "hr_device", "beat_t"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="data/hr_best_w40_s2.npz")
    a = ap.parse_args()
    dev = torch.device(a.device)
    M = np.load("data/novelda_w40_s2.npz", allow_pickle=True)
    out = {k: M[k] for k in META}
    y, subj, rec, fold = M["hr"], M["subject"], M["rec"], M["fold"]
    spec, fb = {}, None
    for r in RADARS:
        D = np.load(f"data/{r}_w40_s2.npz", allow_pickle=True)
        assert (D["key"] == M["key"]).all() and (D["t0"] == M["t0"]).all()
        acc = {"p4h": [], "p6": []}
        for s in range(0, len(y), 128):
            o, fb = chains(torch.as_tensor(D["disp"][s:s + 128].astype(np.float32), device=dev), ("p4h", "p6"))
            for c in acc:
                acc[c].append(o[c].cpu().numpy().astype(np.float16))
        for c in acc:
            spec[f"{r}|{c}"] = np.concatenate(acc[c])
        print(r, "done", flush=True)
    for c in ["p4h", "p6"]:
        spec[f"fused|{c}"] = (sum(spec[f"{r}|{c}"].astype(np.float32) for r in RADARS) / 3).astype(np.float16)
    fb = fb.cpu().numpy()
    fbpm = 60 * fb
    out.update(spec)
    out["fb"] = fb
    R = {}
    for k, S in spec.items():
        r, c = k.split("|")
        R[k] = rec_mean(S, rec)
        out[f"hr_{r}_{c}"], out[f"q_{r}_{c}"] = peak_q(S, fbpm)
        out[f"hr_{r}_{c}_rec"], out[f"q_{r}_{c}_rec"] = peak_q(R[k], fbpm)
    # splits: 0 train, 1 val, 2 test, per fold; normal HR = training-subject mean; gate threshold on train+val
    folds = sorted(set(fold.tolist()))
    sp = np.zeros((len(y), len(folds)), np.int8)
    fixed = np.full(len(y), np.nan, np.float32)
    js = {}
    for f in folds:
        tr, va, te = split(M, f)
        sp[va, f], sp[te, f] = 1, 2
        tv = np.concatenate([tr, va])
        normal = float(np.nanmean(y[tr]))
        hr, q = out["hr_fused_p6_rec"], out["q_fused_p6_rec"]
        t = fit_gate(hr[tv], q[tv], y[tv], normal)
        fixed[te] = np.where(q[te] >= t, hr[te], normal)
        js[f"fold{f}"] = dict(train=sorted(set(subj[tr])), val=sorted(set(subj[va])), test=sorted(set(subj[te])),
                              n_train=int(len(tr)), n_val=int(len(va)), n_test=int(len(te)),
                              n_test_best_case=int(M["best_case"][te].sum()), normal_hr=normal, gate_threshold=t)
    out["split"] = sp
    out["hr_fixed"] = fixed
    enrol = enrol_values(y, subj, rec)
    out["hr_enrol"] = enrol
    out["hr_enrol_rule"] = enrol_rule(R["fused|p4h"], R["fused|p6"], fbpm, enrol)
    np.savez_compressed(a.out, **out)
    json.dump(js, open("data/splits.json", "w"), indent=1)
    with open("data/splits.csv", "w") as fh:
        fh.write("index,key,t0,subject,condition,best_case," + ",".join(f"fold{f}" for f in folds) + "\n")
        names = np.array(["train", "val", "test"])
        for i in range(len(y)):
            fh.write(f"{i},{M['key'][i]},{M['t0'][i]:g},{subj[i]},{M['condition'][i]},{int(M['best_case'][i])}," +
                     ",".join(names[sp[i]]) + "\n")
    for name, p in [("fixed (no labels)", fixed), ("enrolment rule", out["hr_enrol_rule"])]:
        e = np.abs(p - y)
        print(f"{name}: MAE all {np.nanmean(e):.2f}  best case {np.nanmean(e[M['best_case']]):.2f}", flush=True)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
