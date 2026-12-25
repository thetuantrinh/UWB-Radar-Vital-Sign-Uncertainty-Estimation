"""Step 1 (per radar, ~1 min): demodulate every clean window from the IQ data with the project's own demodulator and
cache the displacement locally, with the best-case IQ (for the degradations) and the classical RR estimate and SNR.
    python experiments/prepare.py novelda          # or umain, fmcw; "meta": only the list of windows, 2 s
"""
import json
import os
import sys

import numpy as np
import torch

from common import CACHE, ROOT, codes, sha256, windows
from radarnoise.data import split
from radarnoise.demod import demodulate
from radarnoise.estimators import RR_BAND, band_peak, bp_weight, spectrum


def classical_rr(d):
    """RR (br/min) and SNR of the highest-SNR bin: the classical estimator of the paper and its quality index."""
    S, f = spectrum(d, 20.0)
    pk, snr = band_peak(S * bp_weight(f, *RR_BAND), f, *RR_BAND)
    i, a = snr.argmax(-1), torch.arange(len(d))
    return 60 * pk[a, i], snr[a, i]


def window_list(Z):
    M = {k: Z[k] for k in ["hr", "rr", "rr_depth", "rr_ppg", "rec", "t0", "condition", "distance", "angle",
                           "activity", "best_case", "fold", "subject"]}
    M["code"] = codes(M["subject"])
    sp = np.zeros((len(M["hr"]), 5), np.int8)
    for f in range(5):
        _, va, te = split(M, f)
        sp[va, f], sp[te, f] = 1, 2
    M["split"] = sp
    np.savez(os.path.join(CACHE, "meta.npz"), **M)


def main(radar):
    torch.set_num_threads(2)
    os.makedirs(CACHE, exist_ok=True)
    if radar == "meta":                                        # only the window list: enough for tables.py and figures.py
        window_list(windows())
        return print("window list written")
    done = os.path.join(CACHE, f"{radar}.json")
    if os.path.exists(done):
        return print(radar, "cached")
    src = os.path.join(ROOT, "data", f"{radar}_w40_s2.npz")
    Z = np.load(src, allow_pickle=True)
    if radar == "novelda":
        window_list(Z)
    iq, best = Z["iq"], Z["best_case"]
    D = np.lib.format.open_memmap(os.path.join(CACHE, f"{radar}_disp.npy"), "w+", np.float32, iq.shape)
    rr, snr = np.empty(len(iq), np.float32), np.empty(len(iq), np.float32)
    for s in range(0, len(iq), 256):
        d = torch.nan_to_num(demodulate(radar, torch.as_tensor(iq[s:s + 256])).float(), 0.0)
        D[s:s + 256] = d.numpy()
        a, b = classical_rr(d)
        rr[s:s + 256], snr[s:s + 256] = a.numpy(), b.numpy()
    D.flush()
    np.savez(os.path.join(CACHE, f"{radar}_aux.npz"), best_idx=np.flatnonzero(best), iq_best=iq[best],
             chest_k=Z["chest_k"], cls_rr=rr, cls_snr=snr)
    json.dump(dict(source=os.path.relpath(src, ROOT), sha256=sha256(src), windows=len(iq)), open(done, "w"))
    print(radar, "prepared", D.shape, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
