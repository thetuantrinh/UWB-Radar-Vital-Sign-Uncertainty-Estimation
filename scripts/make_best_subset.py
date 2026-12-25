"""Small best-case subset per radar (0.5 m, facing, still; ~824 windows, ~110 MB) for quick experiments:
data/<radar>_w40_s2_best.npz with the same arrays as the full file."""
import numpy as np

for r in ["fmcw", "novelda", "umain"]:
    Z = np.load(f"data/{r}_w40_s2.npz", allow_pickle=True)
    m = Z["best_case"]
    np.savez(f"data/{r}_w40_s2_best.npz", **{k: Z[k][m] for k in Z.files})
    print(r, m.sum(), "windows", flush=True)
