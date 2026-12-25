"""Per-recording IQ cache (data/iq) -> one training-ready window file per radar: data/<radar>_w40_s2.npz.

Arrays (N windows):
  iq          (N, 16, L) complex64   complex slow-time of 16 range bins at 20 Hz (L = 800 for 40 s)
  disp        (N, 16, L) float16     displacement in mm (FMCW: arctangent phase; UWB: linear I/Q projection),
                                     demodulated on the whole recording then windowed (convenience input; the
                                     noise survey re-demodulates every window after noise injection)
  rel_range   (N, 16) float32        range of each bin relative to the detected chest (m); chest_k = its argmin
  beat_t      (N, 96) float32        heartbeat times (s from window start) from the finger PPG systolic peaks,
                                     nan-padded: the beat-level label (detection / inter-beat intervals / HRV).
                                     PPG peaks arrive ~0.2-0.3 s after the chest's cardiac motion (pulse transit)
  hr, rr      (N,) float32           labels: HR from PPG beats (median interval); RR = mean of depth- and
                                     PPG-derived rates when they agree within 3 br/min, else nan
  rr_depth, rr_ppg, hr_device, resp (depth breathing waveform), ppg (waveform)
  subject, distance, angle, activity, condition, repeat, key, t0
  best_case   (N,) bool              0.5 m, facing, still ("ideal" condition): the cleanest real setting
  fold        (N,) int8              subject-disjoint 5-fold test fold of the subject (same folds as Vital-LM)
    python -m radarnoise.build_windows --win 40 --stride 2
"""
import argparse
import glob
import json
import os

import numpy as np

from . import dsp
from .constants import FS_OUT, RADARS

RADAR_ORDER = ["fmcw", "novelda", "umain"]
RR_AGREE = 3.0
MAX_BEATS = 96                  # 40 s at up to 144 bpm


def subject_folds(subjects, n_folds=5, seed=0):
    subs = sorted(set(subjects))
    perm = list(np.random.RandomState(seed).permutation(subs))
    return [perm[f::n_folds] for f in range(n_folds)]


def demod(name, z):
    lam = RADARS[name]["wavelength_m"]
    f = dsp.phase_to_mm if name == "fmcw" else dsp.linear_displacement
    return np.stack([f(b, lam, FS_OUT) for b in z])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iq", default="data/iq")
    ap.add_argument("--out", default="data")
    ap.add_argument("--win", type=float, default=40.0)
    ap.add_argument("--stride", type=float, default=2.0)
    ap.add_argument("--radars", nargs="+", default=RADAR_ORDER)
    ap.add_argument("--limit", type=int, default=None, help="first N recordings only (smoke test)")
    a = ap.parse_args()
    L, S = int(a.win * FS_OUT), int(a.stride * FS_OUT)
    files = sorted(p for p in glob.glob(os.path.join(a.iq, "*.npz")) if ".tmp." not in p)
    if a.limit:
        files = files[:a.limit]
    metas = [json.load(open(p[:-4] + ".json")) for p in files]
    folds = subject_folds([m["subject"] for m in metas])
    fold_of = {s: f for f, ss in enumerate(folds) for s in ss}
    # labels and metadata (shared by all radars)
    cols = {k: [] for k in ["rec", "t0", "hr", "rr", "rr_depth", "rr_ppg", "hr_device", "resp", "ppg", "beat_t"]}
    for i, p in enumerate(files):
        d = np.load(p)
        n = d["ppg"].shape[0]
        for s in range(0, n - L + 1, S):
            t0, t1 = s / FS_OUT, (s + L) / FS_OUT
            resp = d["resp_depth"][s:s + L]
            rr_d, _ = dsp.resp_rate(resp, FS_OUT)
            rr_p, _ = dsp.resp_rate(d["resp_ppg"][s:s + L], FS_OUT)
            ppg = d["ppg"][s:s + L]
            cols["rec"].append(i); cols["t0"].append(t0)
            cols["hr"].append(dsp.rate_from_events(d["beat_times"], t0, t1, 40, 180))
            bt = d["beat_times"][(d["beat_times"] >= t0) & (d["beat_times"] < t1)] - t0
            cols["beat_t"].append(np.pad(bt[:MAX_BEATS], (0, MAX_BEATS - min(len(bt), MAX_BEATS)), constant_values=np.nan))
            cols["rr_depth"].append(rr_d); cols["rr_ppg"].append(rr_p)
            cols["rr"].append(0.5 * (rr_d + rr_p) if abs(rr_d - rr_p) < RR_AGREE else np.nan)
            cols["hr_device"].append(float(np.median(d["hr_device"][s:s + L])))
            cols["resp"].append((resp - resp.mean()) / (resp.std() + 1e-6))
            cols["ppg"].append((ppg - ppg.mean()) / (ppg.std() + 1e-6))
    rec = np.array(cols.pop("rec"))
    W = {k: np.asarray(v, np.float16 if k in ("resp", "ppg") else np.float32) for k, v in cols.items()}
    W["rec"] = rec
    for k in ["subject", "condition", "activity"]:
        W[k] = np.array([metas[i][k] for i in rec])
    for k in ["distance", "angle"]:
        W[k] = np.array([metas[i][k] for i in rec], np.float32)
    W["repeat"] = np.array([metas[i]["repeat"] for i in rec], np.int8)
    W["key"] = np.array([os.path.basename(files[i])[:-4] for i in rec])
    W["best_case"] = (W["distance"] == 0.5) & (W["condition"] == "ideal")
    W["fold"] = np.array([fold_of[s] for s in W["subject"]], np.int8)
    print(f"windows {len(rec)} from {len(files)} recordings, {len(folds)} folds; best-case windows "
          f"{W['best_case'].sum()}; hr valid {np.isfinite(W['hr']).mean():.3f} rr valid {np.isfinite(W['rr']).mean():.3f}",
          flush=True)
    for name in a.radars:                                   # one radar at a time keeps memory at ~2 GB
        iq = np.zeros((len(rec), 16, L), np.complex64)
        disp = np.zeros((len(rec), 16, L), np.float16)
        rel = np.zeros((len(rec), 16), np.float32)
        cur = -1
        for j, (i, t0) in enumerate(zip(rec, W["t0"])):
            if i != cur:
                d = np.load(files[i]); cur = i
                z = d[f"{name}_iq"]; dd = demod(name, z); rr_m = d[f"{name}_rel_range_m"]
            s = int(round(t0 * FS_OUT))
            iq[j], disp[j], rel[j] = z[:, s:s + L], dd[:, s:s + L], rr_m
        os.makedirs(a.out, exist_ok=True)
        out = os.path.join(a.out, f"{name}_w{a.win:g}_s{a.stride:g}.npz")
        np.savez(out, iq=iq, disp=disp, rel_range=rel, chest_k=np.abs(rel).argmin(1).astype(np.int8), **W)
        print("saved", out, flush=True)


if __name__ == "__main__":
    main()
