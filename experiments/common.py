"""Shared paths and helpers of the experiments (CPU). Inputs come from data/, outputs go to results/networks/."""
import hashlib
import os
import shutil
import sys
import zlib

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.environ.get("R2_OUT", os.path.join(ROOT, "results", "networks"))
CACHE = os.environ.get("R2_CACHE", "/tmp/radarnoise_r2_cache")          # local, rebuilt by prepare.py
first = lambda *p: next((q for q in p if os.path.exists(q)), p[-1])
# tables and figures of the revised paper and of the previous version; reference/ in the public repository
PAPER = first(os.path.join(ROOT, "JERM-Manuscript-R2", "Manuscript-R2"), os.path.join(ROOT, "reference", "paper"))
PREVIOUS = first(os.path.join(ROOT, "JERM-Manuscript-R2", "Manuscript-R1"), os.path.join(ROOT, "reference", "previous"))
RADAR_LIST = ["novelda", "umain", "fmcw"]
FOLDS = range(5)
VITALS = ("rr", "hr")


def run_dir(aug, radar, fold):
    d = os.path.join(OUT, aug, f"{radar}_f{fold}")
    os.makedirs(d, exist_ok=True)
    return d


def meta():
    return dict(np.load(os.path.join(CACHE, "meta.npz"), allow_pickle=True))


def windows():
    """labels, condition and participant of every window: from the window file, or from data/windows.npz (the same without signals)"""
    return np.load(first(os.path.join(ROOT, "data", "novelda_w40_s2.npz"), os.path.join(ROOT, "data", "windows.npz")), allow_pickle=True)


def codes(subject):
    """Participant identifiers -> codes S01..S17, as in data/splits.json."""
    u = sorted(set(subject.tolist()))
    m = {s: f"S{i + 1:02d}" for i, s in enumerate(u)}
    return np.array([m[s] for s in subject])


def put(local, dest):
    """Copy under a temporary name, then rename, so an interrupted copy never looks complete."""
    tmp = dest + ".part"
    shutil.copyfile(local, tmp)
    os.replace(tmp, dest)


def seed_of(*parts):
    return zlib.crc32("|".join(str(p) for p in parts).encode())


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(chunk):
            h.update(b)
    return h.hexdigest()
