"""Pool HRSpecNet test predictions over the 5 folds (results/hr_networks/<calib>_f<k>/preds.npz); per person and pooled MAE,
all conditions and best case. Output results/hr_net_results.txt."""
import glob

import numpy as np

M = np.load("data/hr_best_w40_s2.npz", allow_pickle=True)
y, subj, best = M["hr"], M["subject"], M["best_case"]
subjects = sorted(np.unique(subj), key=lambda s: np.nanmean(y[subj == s]))
L = []
for cond, sel0 in [("all conditions", np.ones(len(y), bool)), ("best case (0.5 m, facing, still)", best)]:
    L.append(f"\n=== {cond} ===")
    L.append(f"{'model':16s} {'MAE':>5s} {'<=5':>4s} {'subjMed':>7s}  " + " ".join(f"{s[:7]:>7s}" for s in subjects))
    for tag in ["none", "prior"]:
        files = sorted(glob.glob(f"results/hr_networks/{tag}_f[0-4]/preds.npz"))
        if len(files) < 5:
            L.append(f"HRSpecNet {tag}: {len(files)}/5 folds"); continue
        p = np.full(len(y), np.nan, np.float32)
        for f in files:
            Z = np.load(f); p[Z["index"]] = Z["pred"]
        e = np.abs(p - y)
        ps = [np.nanmean(e[sel0 & (subj == s)]) for s in subjects]
        L.append(f"{'HRSpecNet ' + tag:16s} {np.nanmean(e[sel0]):5.2f} {100 * np.nanmean(e[sel0] <= 5):4.0f} "
                 f"{np.nanmedian(ps):7.2f}  " + " ".join(f"{v:7.1f}" for v in ps))
txt = "\n".join(L)
print(txt)
open("results/hr_net_results.txt", "w").write(__doc__ + txt + "\n")
