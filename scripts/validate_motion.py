"""Real-vs-simulated check: does the real 'phone use' condition look like simulated body motion?

Metric per window (chest bin, after demodulation): fraction of displacement power in 0.02-3 Hz that lies below,
inside and above the breathing band 0.1-0.6 Hz. Computed on real still and real phone-use windows (0.5 m, facing), and on the still windows
with simulated body motion at each level. Prints medians; CPU only (statistics, no network).
"""
import sys
import numpy as np
import torch
from radarnoise.data import load
from radarnoise.demod import demodulate
from radarnoise.noise import apply, NOISES
from radarnoise.constants import RADARS, FS_OUT


def oob_fraction(d, fs=FS_OUT):
    """(N, 3): power fraction below (0.02-0.1 Hz), inside (0.1-0.6) and above (0.6-3) the breathing band."""
    X = np.abs(np.fft.rfft(d - d.mean(-1, keepdims=True), axis=-1)) ** 2
    f = np.fft.rfftfreq(d.shape[-1], 1 / fs)
    tot = X[:, (f >= 0.02) & (f <= 3)].sum(-1)
    bands = [(0.02, 0.1), (0.1, 0.6), (0.6, 3)]
    return np.stack([X[:, (f >= a) & (f < b)].sum(-1) / tot for a, b in bands], 1)


def main(radar):
    torch.set_num_threads(1)
    W = load(radar)
    near_facing = (W["distance"] == 0.5) & (W["angle"] == 0)
    rng = np.random.RandomState(0)
    sets = {}
    for act in ("still", "phone"):
        idx = np.flatnonzero(near_facing & (W["activity"] == act))
        sets[act] = np.sort(rng.choice(idx, min(400, len(idx)), replace=False))
    out = {}
    for name, idx in sets.items():
        z = torch.as_tensor(W["iq"][idx])
        d = demodulate(radar, z).numpy()[np.arange(len(idx)), W["chest_k"][idx]]
        out[name] = oob_fraction(d)
    z = torch.as_tensor(W["iq"][sets["still"]])
    ctx = dict(k0=torch.as_tensor(W["chest_k"][sets["still"]].astype("int64")), lam=RADARS[radar]["wavelength_m"], fs=FS_OUT)
    for lv in NOISES["body_motion"]["levels"]:
        zn = apply("body_motion", z, lv, torch.Generator().manual_seed(0), ctx)
        d = demodulate(radar, zn).numpy()[np.arange(len(zn)), W["chest_k"][sets["still"]]]
        out[f"sim {lv} mm"] = oob_fraction(d)
    print(f"{radar}: median power fraction  <0.1 Hz | 0.1-0.6 Hz (breathing) | 0.6-3 Hz")
    for k, v in out.items():
        print(f"  {k:12s} " + " | ".join(f"{np.median(v[:, i]):.3f}" for i in range(3)) + f"   n={len(v)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "novelda")
