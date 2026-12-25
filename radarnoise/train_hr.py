"""Train HRSpecNet (radarnoise.hrnet) for one subject-disjoint fold. CUDA only.
    python -m radarnoise.train_hr --fold 0 --calib none|prior
Inputs: data/hr_best_w40_s2.npz (scripts/build_hr_best.py): best-chain spectra, labels, splits.
Output results/hr_networks/<calib>_f<k>/{model.pt, log.jsonl, metrics.json, preds.npz}
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from .data import split
from .hrnet import CalibSampler, HRSpecNet, build_inputs, decode, eval_calib, make_x, target
from .train import amp, cuda_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--calib", default="none", choices=["none", "prior"])
    ap.add_argument("--cache", default="data/hr_best_w40_s2.npz")
    ap.add_argument("--meta", default="data/hr_best_w40_s2.npz")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--drop-radar", type=float, default=0.2, help="per-sample prob. of zeroing each radar's channels")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = cuda_device()
    torch.manual_seed(a.seed); rng = np.random.RandomState(a.seed)
    out = f"results/hr_networks/{a.calib}_f{a.fold}"
    os.makedirs(out, exist_ok=True)
    logf = open(f"{out}/log.jsonl", "w")

    def log(d):
        print(json.dumps(d), flush=True); logf.write(json.dumps(d) + "\n"); logf.flush()

    M = np.load(a.meta, allow_pickle=True)
    W = {k: M[k] for k in ["hr", "subject", "fold", "best_case", "rec"]}
    y, subj, rec = W["hr"].astype(np.float32), W["subject"], W["rec"]
    spec, fbpm = build_inputs(a.cache, rec)
    tr, va, te = split(W, a.fold)
    S = torch.as_tensor(spec, device=dev)                           # (N, 16, F) fp16
    Y = torch.as_tensor(y, device=dev)
    use_cal = a.calib == "prior"
    sampler = CalibSampler(y, subj, rec)
    cal_eval = torch.as_tensor(eval_calib(y, subj, rec), device=dev)
    model = HRSpecNet(17 + use_cal).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * max(1, len(tr) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps + 1, pct_start=0.1)
    log(dict(setup=vars(a), n_train=len(tr), n_val=len(va), n_test=len(te),
             params_M=sum(p.numel() for p in model.parameters()) / 1e6))

    def predict(idx):
        model.eval(); P, C = [], []
        with torch.no_grad():
            for s in range(0, len(idx), 512):
                j = torch.as_tensor(idx[s:s + 512], device=dev)
                with amp():
                    lo = model(make_x(S[j], fbpm, cal_eval[j] if use_cal else None))
                p, c = decode(lo, fbpm)
                P.append(p.cpu()); C.append(c.cpu())
        return torch.cat(P).numpy(), torch.cat(C).numpy()

    best, best_state, bad = np.inf, None, 0
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tot = n = 0
        perm = rng.permutation(tr)
        for s in range(0, len(perm) - a.batch // 2, a.batch):
            jn = perm[s:s + a.batch]
            j = torch.as_tensor(jn, device=dev)
            x = S[j].float()
            if a.drop_radar > 0:                                    # radar dropout: channels 4 per radar
                keep = (torch.rand(len(j), 4, device=dev) > a.drop_radar).float()
                keep[keep.sum(1) == 0, 3] = 1
                x = x * keep.repeat_interleave(4, 1)[:, :, None]
            c = torch.as_tensor(sampler(jn, rng), device=dev) if use_cal else None
            with amp():
                lo = model(make_x(x, fbpm, c))
            loss = -(target(Y[j], fbpm) * lo.float().log_softmax(1)).sum(1).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); tot += float(loss); n += 1
        pv, _ = predict(va)
        v = float(np.nanmean(np.abs(pv - y[va])))
        log(dict(epoch=ep, train=tot / max(n, 1), val_hr=v, sec=round(time.time() - t0, 1)))
        if v < best:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state)
    torch.save(dict(model=best_state, args=vars(a)), f"{out}/model.pt")
    pt, ct = predict(te)
    bc = W["best_case"][te]
    e = np.abs(pt - y[te])
    m = dict(fold=a.fold, calib=a.calib, val_hr=best,
             test_all=dict(hr=float(e.mean()), le5=float((e <= 5).mean())),
             test_best_case=dict(hr=float(e[bc].mean()), le5=float((e[bc] <= 5).mean())))
    np.savez(f"{out}/preds.npz", index=te, pred=pt, conf=ct)
    json.dump(m, open(f"{out}/metrics.json", "w"), indent=1)
    log(dict(test=m))


if __name__ == "__main__":
    main()
