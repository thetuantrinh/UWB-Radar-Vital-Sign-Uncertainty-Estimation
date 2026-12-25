"""Step 2: train the 5-member Laplace ensemble (--kind ens; member 0 is also the MC-dropout network) or the evidential
network (--kind der) of one radar and fold. Same data order, initial weights, loss, optimizer, schedule, joint gradient
clipping and settings as the previous version of the paper. Differences: runs on CUDA (FP16, as before) or CPU (FP32); the two kinds
are separate jobs, so the evidential network has its own dropout seed; training resumes after an interruption; and all
weights are saved. Logs, next to the weights:
  <kind>_steps.csv    every batch: loss (total, RR, HR) per network, learning rate, gradient norm, skipped FP16 steps
  <kind>_epochs.csv   every epoch: running training loss and MAE (dropout on), then loss, NLL, MAE, RMSE, bias, raw 95 %
                      coverage and mean uncertainties on the clean training (train_*) and validation (val_*) windows
  <kind>.json         settings, seeds, participants, hashes and the same epoch log
The validation values are only recorded: no early stopping or model selection, the weights are those of the last epoch.
Test participants are never read here.
    python experiments/train.py --radar novelda --fold 0 --kind ens [--aug noise]
"""
import argparse
import csv
import json
import math
import os
import platform
import time

import numpy as np
import torch

from common import CACHE, ROOT, put, run_dir, seed_of, sha256
from common import meta as load_meta
from radarnoise.train_uncertainty import batches, laplace_beta_nll, prepare_inputs
from radarnoise.uncertainty_model import RadarEvidentialNet, RadarUncertaintyNet, evidential_der_loss

SOURCES = ["radarnoise/uncertainty_model.py", "radarnoise/train_uncertainty.py", "radarnoise/noise.py",
           "radarnoise/demod.py", "radarnoise/data.py", "experiments/train.py"]


def loss_of(kind, o, hr, rr):
    """Total training loss (HR + 0.6 RR) and its HR and RR parts."""
    if kind == "der":
        h = evidential_der_loss(hr, o["hr_gamma"], o["hr_nu"], o["hr_alpha"], o["hr_beta"])
        r = evidential_der_loss(rr, o["rr_gamma"], o["rr_nu"], o["rr_alpha"], o["rr_beta"])
    else:
        h, r = laplace_beta_nll(hr, o["hr_mu"], o["hr_b"]), laplace_beta_nll(rr, o["rr_mu"], o["rr_b"])
    return h + 0.6 * r, h, r


@torch.no_grad()
def assess(kind, models, X, hr, rr):
    """Loss and metrics on clean windows in evaluation mode and FP32, as in evaluate.py. Draws no random numbers."""
    outs = []
    for m in models:
        m.eval()
        acc = [m(X[s:s + 256]) for s in range(0, len(X), 256)]
        outs.append({k: torch.cat([o[k].float() for o in acc]) for k in acc[0]})
        m.train()
    L = [loss_of(kind, o, hr, rr) for o in outs]
    r = {n: [float(x[i]) for x in L] for i, n in enumerate(("loss", "loss_hr", "loss_rr"))}
    for v, y in (("rr", rr), ("hr", hr)):
        k = torch.isfinite(y)
        if kind == "der":
            g, nu, al, be = (outs[0][f"{v}_{n}"] for n in ("gamma", "nu", "alpha", "beta"))
            r[f"nll_{v}"] = [float(evidential_der_loss(y, g, nu, al, be, lam=0.0))]
            pred, ale2, epi2 = g, be / (al - 1), be / (nu * (al - 1))
        else:
            mu, b = (torch.stack([o[f"{v}_{n}"] for o in outs]) for n in ("mu", "b"))
            r[f"nll_{v}"] = [float(laplace_beta_nll(y, i, j, beta=0.0)) for i, j in zip(mu, b)]
            r[f"mae_{v}_net"] = [float((i - y)[k].abs().mean()) for i in mu]
            pred, ale2, epi2 = mu.mean(0), (2 * b ** 2).mean(0), mu.var(0, unbiased=True)
        e, st = (pred - y)[k], (ale2 + epi2).sqrt()[k]
        r.update({f"mae_{v}": float(e.abs().mean()), f"rmse_{v}": float(e.pow(2).mean().sqrt()),
                  f"bias_{v}": float(e.mean()), f"cover95raw_{v}": float((e.abs() <= 1.96 * st).float().mean()),
                  f"ale_{v}": float(ale2.sqrt()[k].mean()), f"epi_{v}": float(epi2.sqrt()[k].mean())})
    return r


def tidy(x):
    """Six significant digits for the logs; non-finite numbers become None (empty in the CSV, null in the JSON)."""
    if isinstance(x, dict):
        return {k: tidy(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [tidy(v) for v in x]
    return (float(f"{x:.6g}") if math.isfinite(x) else None) if isinstance(x, float) else x


def write_csv(rows, local, dest):
    flat = [{f"{k}_{i}" if isinstance(v, list) else k: w for k, v in r.items()
             for i, w in enumerate(v if isinstance(v, list) else [v])} for r in rows]
    with open(local, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)
    put(local, dest)
    os.remove(local)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--radar", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--kind", required=True, choices=["ens", "der"])
    ap.add_argument("--aug", default="none", choices=["none", "noise"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--max-batches", type=int, default=0, help="test only")
    ap.add_argument("--stop-after", type=int, default=0, help="test only: exit after this epoch, as if interrupted")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if cuda else "cpu")
    torch.backends.cudnn.benchmark = True
    out = run_dir(a.aug, a.radar, a.fold)
    final = os.path.join(out, f"{a.kind}.pt")
    if os.path.exists(final):
        return print("exists, skipping", final)

    M = load_meta()
    tr = np.flatnonzero(M["split"][:, a.fold] == 0)[::2]                      # every second training window
    hr = torch.as_tensor(M["hr"], dtype=torch.float32, device=dev)
    rr = torch.as_tensor(M["rr"], dtype=torch.float32, device=dev)
    va = np.flatnonzero(M["split"][:, a.fold] == 1)                           # validation participants: logged only
    if a.max_batches:
        va = va[:256]
    D = np.load(os.path.join(CACHE, f"{a.radar}_disp.npy"), mmap_mode="r")
    X, XV = (torch.as_tensor(np.array(D[i]), device=dev) for i in (tr, va))   # clean displacement
    n_log = 256 if a.max_batches else len(tr)
    trt, vat = torch.as_tensor(tr[:n_log], device=dev), torch.as_tensor(va, device=dev)
    if a.aug == "noise":                                                      # degraded on the fly, needs the IQ
        Z = np.load(os.path.join(ROOT, "data", f"{a.radar}_w40_s2.npz"), allow_pickle=True)
        G = dict(iq=torch.as_tensor(Z["iq"], device=dev),
                 chest_k=torch.as_tensor(Z["chest_k"].astype(np.int64), device=dev))
    else:
        where = {int(i): p for p, i in enumerate(tr)}

    torch.manual_seed(1000 * a.fold + 1)
    members = [RadarUncertaintyNet(k_bins=16, width=64, p_drop=0.2) for _ in range(5)]
    models = members if a.kind == "ens" else [RadarEvidentialNet(k_bins=16, width=64, p_drop=0.1)]
    if a.kind == "der":                                                       # own dropout stream (separate job)
        torch.manual_seed(seed_of("der", a.radar, a.fold))
    seed = a.fold if a.kind == "ens" else a.fold + 50
    for m in models:
        m.to(dev).train()
    params = [q for m in models for q in m.parameters()]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    rng = np.random.RandomState(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)

    ck_name = f"{a.kind}.ckpt"
    ck_drive = os.path.join(out, ck_name)
    ck_local = os.path.join(CACHE, "_".join([a.aug, a.radar, str(a.fold), ck_name, str(os.getpid())]))
    first, log, steps = 1, [], []
    if os.path.exists(ck_drive):
        c = torch.load(ck_drive, map_location="cpu", weights_only=False)
        for m, s in zip(models, c["models"]):
            m.load_state_dict(s)
        opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); scaler.load_state_dict(c["scaler"])
        rng.set_state(c["np"]); gen.set_state(c["gen"]); torch.set_rng_state(c["cpu"])
        if cuda and c["cuda"] is not None:
            torch.cuda.set_rng_state(c["cuda"])
        first, log, steps = c["epoch"] + 1, c["log"], c["steps"]
        print("resuming at epoch", first, flush=True)

    for ep in range(first, a.epochs + 1):
        t0, nb, lr, n = time.time(), 0, opt.param_groups[0]["lr"], len(steps)
        err = torch.zeros(2, 2, device=dev)                                   # running (RR, HR) x (|error| sum, count)
        for j in batches(tr, a.batch, shuffle=True, rng=rng):
            jt = torch.as_tensor(j, device=dev)
            if a.aug == "noise":
                x = prepare_inputs(a.radar, G, jt, aug=True, gen=gen)
            else:
                x = X[torch.as_tensor([where[int(i)] for i in j], device=dev)]
            opt.zero_grad()
            parts = []
            for i, m in enumerate(models):                                    # disjoint parameters: same gradients
                with torch.autocast(dev.type, dtype=torch.float16, enabled=cuda):
                    o = m(x)
                o = {k: v.float() for k, v in o.items()}
                ls = loss_of(a.kind, o, hr[jt], rr[jt])
                scaler.scale(ls[0]).backward()
                parts.append(torch.stack(ls).detach())
                for q, (v, y) in enumerate((("rr", rr[jt]), ("hr", hr[jt]))):
                    d = (o[f"{v}_gamma" if a.kind == "der" else f"{v}_mu"].detach() - y).abs()
                    k = torch.isfinite(d)
                    err[q] += torch.stack([d[k].sum(), k.sum().float()])
            scaler.unscale_(opt)
            gn = float(torch.nn.utils.clip_grad_norm_(params, 5.0))
            scaler.step(opt)
            scaler.update()
            nb += 1
            p = torch.stack(parts).cpu().tolist()
            steps.append(dict(epoch=ep, batch=nb, lr=lr, loss=[x[0] for x in p], loss_rr=[x[2] for x in p],
                              loss_hr=[x[1] for x in p], grad_norm=gn, skipped=int(not math.isfinite(gn))))
            if a.max_batches and nb >= a.max_batches:
                break
        sched.step()
        now, t1 = steps[n:], time.time()
        mean = lambda k: np.mean([s[k] for s in now], 0).tolist()
        ok = [s["grad_norm"] for s in now if not s["skipped"]]
        row = dict(epoch=ep, lr=lr, batches=nb, skipped_steps=nb - len(ok), grad_norm=float(np.mean(ok)) if ok else None,
                   running_loss=mean("loss"), running_loss_rr=mean("loss_rr"), running_loss_hr=mean("loss_hr"),
                   running_mae_rr=float(err[0, 0] / err[0, 1]), running_mae_hr=float(err[1, 0] / err[1, 1]),
                   train_seconds=t1 - t0)
        for name, x, i in (("train", X[:n_log], trt), ("val", XV, vat)):
            row.update({f"{name}_{k}": v for k, v in assess(a.kind, models, x, hr[i], rr[i]).items()})
        row["log_seconds"] = time.time() - t1
        log.append(tidy(row))
        print(json.dumps(log[-1]), flush=True)
        for rows, what in ((log, "epochs"), (steps, "steps")):
            write_csv(tidy(rows), f"{ck_local}.{what}", os.path.join(out, f"{a.kind}_{what}.csv"))
        if ep < a.epochs and (ep % 5 == 0 or not cuda or ep == a.stop_after):
            torch.save(dict(models=[m.state_dict() for m in models], opt=opt.state_dict(), sched=sched.state_dict(),
                            scaler=scaler.state_dict(), np=rng.get_state(), gen=gen.get_state(),
                            cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if cuda else None,
                            epoch=ep, log=log, steps=steps), ck_local)
            put(ck_local, ck_drive)
        if ep == a.stop_after:
            return print("stopped for the resume test")

    torch.save([m.cpu().state_dict() for m in models], ck_local)
    put(ck_local, final)
    os.remove(ck_local)
    if os.path.exists(ck_drive):
        os.remove(ck_drive)                                                   # this script's own resume file
    code = M["code"]
    parts = {n: sorted(set(code[M["split"][:, a.fold] == k].tolist())) for k, n in enumerate(["train", "val", "test"])}
    json.dump(dict(vars(a), device=torch.cuda.get_device_name(0) if cuda else platform.processor(), torch=torch.__version__,
                   precision="fp16" if cuda else "fp32", init_seed=1000 * a.fold + 1, batch_order_seed=seed,
                   participants=parts, train_windows=len(tr), val_windows=len(va),
                   model_selection="none: last epoch, validation values are only recorded", weights_sha256=sha256(final),
                   data=json.load(open(os.path.join(CACHE, f"{a.radar}.json"))),
                   code_sha256={s: sha256(os.path.join(ROOT, s)) for s in SOURCES}, log=log),
              open(os.path.join(out, f"{a.kind}.json"), "w"), indent=1)
    print("saved", final, flush=True)


if __name__ == "__main__":
    main()
