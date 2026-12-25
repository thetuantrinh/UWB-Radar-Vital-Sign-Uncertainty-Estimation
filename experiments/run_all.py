"""Run every job (prepare, train, evaluate) with a worker pool; finished jobs are skipped, so the same command resumes.
    python experiments/run_all.py                 # the 15 clean-trained runs of the main tables, then the ablation
    python experiments/run_all.py --aug none      # main runs only
    python experiments/run_all.py --status
"""
import argparse
import os
import subprocess
import sys
import time

import torch

from common import CACHE, FOLDS, OUT, RADAR_LIST

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = {"ens": "ens.pt", "der": "der.pt", "eval": "pred.npz"}


def auto_workers():
    cpu = os.cpu_count() or 1
    if not torch.cuda.is_available():
        return cpu
    gb = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    return 1 if gb < 20 else max(1, min(6, cpu // 2))


def path(j):
    aug, r, f, k = j
    return os.path.join(OUT, aug, f"{r}_f{f}", FILES[k])


def command(j, threads):
    aug, r, f, k = j
    c = [sys.executable, os.path.join(HERE, "evaluate.py" if k == "eval" else "train.py"), "--radar", r, "--fold", str(f),
         "--aug", aug, "--threads", str(threads)]
    return c + ([] if k == "eval" else ["--kind", k])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aug", nargs="+", default=["none", "noise"])
    ap.add_argument("--workers", type=int, default=0, help="0: chosen from the device")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    jobs = [(g, r, f, k) for g in a.aug for k in ("ens", "der", "eval") for r in RADAR_LIST for f in FOLDS]
    if a.status:
        for g in a.aug:
            print(g, {k: f"{sum(os.path.exists(path(j)) for j in jobs if j[0] == g and j[3] == k)}/15" for k in FILES})
        return
    n = a.workers or auto_workers()
    threads = max(1, (os.cpu_count() or 1) // n)
    dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"device {dev}, {n} parallel job(s), {threads} thread(s) each", flush=True)
    os.makedirs(CACHE, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), R2_CACHE=CACHE)
    if any(p.wait() for p in [subprocess.Popen([sys.executable, os.path.join(HERE, "prepare.py"), r], env=env)
                              for r in RADAR_LIST]):
        raise SystemExit("prepare failed")
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    todo = [j for j in jobs if not os.path.exists(path(j))]
    tries, running, t0, failed = {}, {}, time.time(), []
    print(f"{len(jobs) - len(todo)} of {len(jobs)} jobs already done", flush=True)
    while todo or running:
        for j in list(todo):
            if len(running) >= n:
                break
            if j[3] == "eval" and not all(os.path.exists(path((*j[:3], k))) for k in ("ens", "der")):
                continue
            todo.remove(j)
            fh = open(os.path.join(OUT, "logs", "_".join(map(str, j)) + ".log"), "a")
            running[j] = (subprocess.Popen(command(j, threads), stdout=fh, stderr=subprocess.STDOUT, env=env), time.time())
        if not running:
            print("jobs that cannot start because an earlier one failed:", todo)
            break
        time.sleep(2)
        for j, (p, t) in list(running.items()):
            if p.poll() is None:
                continue
            del running[j]
            ok = p.returncode == 0 and os.path.exists(path(j))
            tries[j] = tries.get(j, 0) + 1
            print(f"[{(time.time() - t0) / 60:6.1f} min] {'done  ' if ok else 'FAILED'} {'/'.join(map(str, j))} "
                  f"({(time.time() - t) / 60:.1f} min); {len(todo)} waiting", flush=True)
            if not ok:
                (todo if tries[j] < 2 else failed).append(j)
    print("all done" if not failed and not todo else f"finished with failures: {failed}", flush=True)
    if os.path.exists(os.path.join(HERE, "metrics.py")):                      # tables of every loss and metric
        subprocess.call([sys.executable, os.path.join(HERE, "metrics.py")], env=env)


if __name__ == "__main__":
    main()
