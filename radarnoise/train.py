"""Train VitalNet for one radar and one subject-disjoint fold (CUDA only).

Inputs are always demodulated from IQ on the GPU (radarnoise.demod), so clean training and noise-augmented training
(--aug noise: radarnoise.noise.random_noise on the IQ before demodulation) see the same pipeline as the survey.
    python -m radarnoise.train --radar novelda --fold 0 --train-cond best --aug none
Output runs/<radar>_<cond>_<aug>_f<k>/{model.pt, log.jsonl, metrics.json}
"""
import argparse
import json
import os
import socket
import time

import numpy as np
import torch

from .constants import FS_OUT, RADARS
from .data import load, split
from .demod import demodulate
from .model import VitalNet
from .noise import random_noise


def cuda_device():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable: refusing to train on CPU")
    i = torch.cuda.current_device()
    free, total = torch.cuda.mem_get_info(i)
    print(f"host={socket.gethostname()} cuda={torch.version.cuda} gpu={torch.cuda.get_device_name(i)} "
          f"count={torch.cuda.device_count()} mem_free={free / 2**30:.1f}/{total / 2**30:.1f} GiB", flush=True)
    return torch.device("cuda", i)


def amp():
    """bf16 autocast where the GPU supports it (A100, A5000, L4...); full precision otherwise (e.g. Colab T4)."""
    try:
        ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:                                     # torch < 2.3
        ok = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=ok)


def laplace_nll(y, mu, b):
    ok = torch.isfinite(y)
    if not ok.any():
        return mu.sum() * 0
    return ((y[ok] - mu[ok]).abs() / b[ok] + torch.log(b[ok])).mean()


def batches(idx, bs, shuffle, rng):
    idx = rng.permutation(idx) if shuffle else idx
    for s in range(0, len(idx), bs):
        if shuffle and len(idx) - s < bs // 2:
            break
        yield idx[s:s + bs]


def inputs(radar, G, j, aug, gen):
    z = G["iq"][j]
    if aug:
        ctx = dict(k0=G["chest_k"][j], lam=RADARS[radar]["wavelength_m"], fs=FS_OUT)
        z = random_noise(z, gen, ctx)
        z = z * torch.exp(1j * 2 * np.pi * torch.rand((len(z), 1, 1), generator=gen, device=z.device))  # carrier phase
    d = demodulate(radar, z)
    return torch.nan_to_num(d.float(), 0.0)


@torch.no_grad()
def predict(model, radar, G, idx, bs=256):
    model.eval()
    out = {"rr_mu": [], "rr_b": [], "hr_mu": [], "hr_b": []}
    for j in batches(idx, bs, False, None):
        with amp():
            o = model(inputs(radar, G, torch.as_tensor(j, device=G["iq"].device), False, None))
        for k in out:
            out[k].append(o[k].float().cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def mae(p, y):
    ok = np.isfinite(y)
    return float(np.abs(p[ok] - y[ok]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--radar", required=True, choices=list(RADARS))
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--train-cond", default="best", choices=["best", "all"])
    ap.add_argument("--aug", default="none", choices=["none", "noise"])
    ap.add_argument("--data", default="data/{radar}_w40_s2.npz")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = cuda_device()
    torch.manual_seed(a.seed); rng = np.random.RandomState(a.seed)
    gen = torch.Generator(device=dev); gen.manual_seed(a.seed)
    out = f"runs/{a.radar}_{a.train_cond}_{a.aug}_f{a.fold}"
    os.makedirs(out, exist_ok=True)
    logf = open(f"{out}/log.jsonl", "a")
    def log(d):
        print(json.dumps(d), flush=True); logf.write(json.dumps(d) + "\n"); logf.flush()

    W = load(a.radar, a.data)
    tr, va, te = split(W, a.fold, a.train_cond)
    G = dict(iq=torch.as_tensor(W["iq"], device=dev), chest_k=torch.as_tensor(W["chest_k"].astype(np.int64), device=dev),
             hr=torch.as_tensor(W["hr"], device=dev), rr=torch.as_tensor(W["rr"], device=dev))
    model = VitalNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    steps = a.epochs * max(1, len(tr) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps + 1, pct_start=0.1)
    log(dict(setup=vars(a), n_train=len(tr), n_val=len(va), n_test=len(te),
             params_M=sum(p.numel() for p in model.parameters()) / 1e6))
    best, best_state, bad = float("inf"), None, 0
    hr_sd, rr_sd = np.nanstd(W["hr"][tr]), np.nanstd(W["rr"][tr])
    for ep in range(a.epochs):
        t0 = time.time(); model.train(); tot, n = 0.0, 0
        for j in batches(tr, a.batch, True, rng):
            jt = torch.as_tensor(j, device=dev)
            with amp():
                o = model(inputs(a.radar, G, jt, a.aug == "noise", gen))
            loss = laplace_nll(G["rr"][jt], o["rr_mu"], o["rr_b"]) + laplace_nll(G["hr"][jt], o["hr_mu"], o["hr_b"])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); tot += float(loss); n += 1
        P = predict(model, a.radar, G, va)
        v_rr, v_hr = mae(P["rr_mu"], W["rr"][va]), mae(P["hr_mu"], W["hr"][va])
        score = v_rr / rr_sd + v_hr / hr_sd                    # validation: MAE in units of the label spread
        log(dict(epoch=ep, train=tot / max(n, 1), val_rr=v_rr, val_hr=v_hr, score=score, sec=round(time.time() - t0, 1)))
        if score < best:
            best, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state)
    torch.save(dict(model=best_state, args=vars(a)), f"{out}/model.pt")
    P = predict(model, a.radar, G, te)
    bc = W["best_case"][te]
    m = dict(fold=a.fold, best_score=best,
             test_all=dict(rr=mae(P["rr_mu"], W["rr"][te]), hr=mae(P["hr_mu"], W["hr"][te])),
             test_best_case=dict(rr=mae(P["rr_mu"][bc], W["rr"][te][bc]), hr=mae(P["hr_mu"][bc], W["hr"][te][bc])))
    json.dump(m, open(f"{out}/metrics.json", "w"), indent=1)
    log(dict(test=m))


if __name__ == "__main__":
    main()
