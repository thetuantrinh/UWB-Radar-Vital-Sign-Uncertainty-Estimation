"""Raw radar files -> per-recording complex slow-time (IQ) cache: data/iq/<key>.npz.

For each radar separately: complex baseband of 16 contiguous range bins around the chest (UWB: centred on the
automatically selected chest bin; FMCW: fixed bins 2..17 because its 0.18 m bins make the chest ambiguous), resampled
to 20 Hz on the recording's common time base. Keeping IQ (not displacement) is what allows physically meaningful
noise injection before demodulation (radarnoise.noise).

Recording/file matching, the common length n_out and the labels (PPG beat times, depth breathing, PPG-derived
breathing, device HR) are taken from the verified Vital-LM cache (labels_v2/<key>.json/.npz; 1013 good recordings),
so both projects use identical alignment and labels.
    python -m radarnoise.build_iq --subject-index 0          # one subject (Slurm array, slurm/build_iq.sbatch)
"""
import argparse
import glob
import json
import os
import time

import numpy as np

from . import dsp
from .constants import RADARS, FMCW_CHIRPS, FMCW_SAMPLES, FMCW_RX, FS_OUT

K_BINS = 16
# DC / antenna-coupling bins and FIR edge bins of the UWB downconversion (same as Vital-LM).
EXCLUDE = {"fmcw": set(range(0, 2)), "novelda": set(range(0, 10)) | set(range(395, 405)),
           "umain": set(range(0, 10)) | set(range(139, 149))}


def load_fmcw(path):
    import h5py
    with h5py.File(path, "r") as h:
        keys = sorted(h.keys(), key=int)
        raw = np.stack([h[k][()] for k in keys])
    x = raw.reshape(len(raw), FMCW_CHIRPS, FMCW_SAMPLES, 2, FMCW_RX).astype(np.float32)
    c = x[:, :, :, 0, :] + 1j * x[:, :, :, 1, :]
    R = np.fft.fft(c * np.blackman(FMCW_SAMPLES)[None, None, :, None], axis=2).mean(axis=1)     # (F, bin, rx)
    ref = R[..., :1]
    rot = np.exp(-1j * np.angle((R * np.conj(ref)).mean(axis=0, keepdims=True)))
    return (R * rot).sum(-1)                                                                     # (F, bin)


def load_uwb(path, name, drop_first_col):
    M = np.loadtxt(path, delimiter=",")
    if drop_first_col:
        M = M[:, 1:]
    spec = RADARS[name]
    f_if = dsp.estimate_if(M, spec["f_if"])
    return dsp.downconvert_fast_time(M, f_if, spec["if_bw"]), f_if


def radar_iq(name, Z, n_out):
    spec = RADARS[name]
    chest, scores = dsp.select_chest_bin(Z, spec["wavelength_m"], spec["fs"], exclude=EXCLUDE[name])
    if name == "fmcw":
        bins = np.arange(2, 2 + K_BINS)
    else:
        lo = int(np.clip(chest - K_BINS // 2, 0, Z.shape[1] - K_BINS))
        bins = lo + np.arange(K_BINS)
    z = Z[:, bins].T                                                                              # (K, F)
    iq = dsp.resample_to(z.real, spec["fs"], FS_OUT, n_out) + 1j * dsp.resample_to(z.imag, spec["fs"], FS_OUT, n_out)
    return dict(iq=iq.astype(np.complex64), bins=bins.astype(np.int16), chest_bin=int(chest),
                chest_score=float(scores[chest]), rel_range_m=((bins - chest) * spec["bin_m"]).astype(np.float32),
                n_bins=int(Z.shape[1]))


def files_for(data_dir, meta, key):
    s, d, c, r = meta["subject"], meta["distance"], meta["condition"], meta["repeat"]
    base = os.path.join(data_dir, s, f"{s}_sit_{d:g}_{c}_repeat")
    ts = meta["csv_take"]
    f = dict(fmcw=f"{base}{r}_DCA1000EVM.hdf5")
    for kind in ["novelda", "umain"]:
        g = glob.glob(f"{base}*_{ts}_{kind.upper()}.csv")
        if len(g) != 1:
            raise FileNotFoundError(f"{key}: {kind} take {ts}: {g}")
        f[kind] = g[0]
    if not os.path.exists(f["fmcw"]):
        raise FileNotFoundError(f["fmcw"])
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--labels", default="labels_v2")
    ap.add_argument("--out", default="data/iq")
    ap.add_argument("--subject-index", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    metas = {}
    for js in sorted(glob.glob(os.path.join(a.labels, "*.json"))):
        m = json.load(open(js))
        if m.get("ok"):
            metas[os.path.basename(js)[:-5]] = m
    subjects = sorted({m["subject"] for m in metas.values()})
    if a.subject_index is not None:
        subjects = [subjects[a.subject_index]]
    done = 0
    for key, m in sorted(metas.items()):
        if m["subject"] not in subjects or (a.limit is not None and done >= a.limit):
            continue
        out = os.path.join(a.out, key + ".npz")
        if (os.path.exists(out) or glob.glob(f"{out[:-4]}.*.tmp.npz")) and not a.overwrite:
            continue
        t0 = time.time()
        try:
            f = files_for(a.data, m, key)
            n_out = m["qc"]["n_out"]
            Zs = dict(fmcw=load_fmcw(f["fmcw"]), novelda=load_uwb(f["novelda"], "novelda", True)[0],
                      umain=load_uwb(f["umain"], "umain", False)[0])
            arr, info = {}, {}
            for name, Z in Zs.items():
                r = radar_iq(name, Z, n_out)
                arr[f"{name}_iq"], arr[f"{name}_rel_range_m"], arr[f"{name}_bins"] = r["iq"], r["rel_range_m"], r["bins"]
                info[name] = dict(chest_bin=r["chest_bin"], chest_score=r["chest_score"], n_bins=r["n_bins"])
            L = dict(np.load(os.path.join(a.labels, key + ".npz")))
            for k in ["ppg", "beat_times", "hr_device", "resp_ppg", "resp_depth"]:
                arr[k] = L[k]
            tmp = f"{out[:-4]}.{os.getpid()}.tmp.npz"        # atomic: several workers may share the output dir
            np.savez(tmp, **arr)
            meta = {k: m[k] for k in ["subject", "distance", "condition", "repeat", "activity", "angle"]}
            meta.update(n_out=n_out, radars=info, csv_take=m["csv_take"], seconds=round(time.time() - t0, 1))
            json.dump(meta, open(tmp[:-4] + ".json", "w"), indent=1)
            os.replace(tmp[:-4] + ".json", out[:-4] + ".json")
            os.replace(tmp, out)
            print(f"{key} ok {meta['seconds']}s", flush=True)
        except Exception as e:
            print(f"{key} FAILED {e!r}", flush=True)
        done += 1


if __name__ == "__main__":
    main()
