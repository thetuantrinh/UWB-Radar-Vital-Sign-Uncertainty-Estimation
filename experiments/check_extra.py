"""Compare the figures of extra_figures.py with the published PDF files, object by object (needs pymupdf).
    python experiments/check_extra.py --new DIR [--published FOLDER]
For each figure: every drawn curve, marker and line is matched with the nearest one of the same colour; the largest distance is
given in points of the page (a line is 0.5-1 pt wide). Texts are compared as strings; images as mean pixel difference (0-255).
Exit code 1 if a figure (other than rr_curves, or those of KNOWN for the files of version R1) has a shape without a partner (within 3 pt) or one that is more than 1 pt away
(LEGEND: 2 pt for the legend keys, which hold no data).
"""
import argparse
import os
import sys
from collections import Counter

import numpy as np
import pymupdf

from common import PREVIOUS

KNOWN = {"noise_gallery": "the label 0.3 rad/sqrt(s) is pasted over the printed figure",
         "heatmap_delta": "two pasted labels; seven printed values were rounded twice (0.1 off)",
         "rr_curves": "panels are placed up to 3 pt elsewhere; the plotted values are compared by check_rebuilt.py",
         "waveforms": "the setting of the FMCW heartbeat example is unknown"}
# number of legend keys, drawn last; matplotlib 3.11 places them 0.4-1.05 pt from their position in 3.10 (printed figures)
LEGEND = {"fusion_rr": 3, "supp_fusion_hr": 3}
FIGS = ["dataset", "noise_gallery", "heatmap_delta", "eta_collapse", "hr_person"]


def shapes(page):
    out = []
    for d in page.get_drawings():
        p = [(v.x, v.y) for i in d["items"] if i[0] in "lc" for v in (i[1], i[-1])] or [(d["rect"].x0, d["rect"].y0), (d["rect"].x1, d["rect"].y1)]
        c = d["color"] or d.get("fill")
        out.append((d["type"], tuple(round(255 * v) for v in c), np.array(p)))
    return out


def distance(p, q):
    """largest vertical/point distance of two shapes; long curves are compared at the same x when x is monotonic"""
    if min(len(p), len(q)) > 60 and (np.diff(p[:, 0]) >= -1e-3).all() and (np.diff(q[:, 0]) >= -1e-3).all():
        x = np.linspace(max(p[0, 0], q[0, 0]), min(p[-1, 0], q[-1, 0]), 3000)
        return max(np.percentile(np.abs(np.interp(x, *p.T) - np.interp(x, *q.T)), 99), abs(p[0, 0] - q[0, 0]), abs(p[-1, 0] - q[-1, 0]))
    if p.shape == q.shape:
        return np.abs(p - q).max()
    return max(np.abs(p.min(0) - q.min(0)).max(), np.abs(p.max(0) - q.max(0)).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--published", default=os.path.join(PREVIOUS, "figs"))
    ap.add_argument("--only", nargs="+", default=FIGS)
    a = ap.parse_args()
    bad, known = [], {k: v for k, v in KNOWN.items() if k == "rr_curves" or os.path.abspath(a.published).startswith(PREVIOUS)}
    for n in a.only:
        if not os.path.exists(f"{a.published}/{n}.pdf"):
            continue
        A, B = (pymupdf.open(f"{d}/{n}.pdf")[0] for d in (a.published, a.new))
        P, Q, worst, missing, far = shapes(A), shapes(B), [], 0, False
        free = list(range(len(Q)))
        for i, (t, c, p) in enumerate(P):
            m = [(distance(p, Q[j][2]), j) for j in free if Q[j][1] == c]
            if not m or min(m)[0] > 3:
                missing += 1
                worst.append((99, t, c, p.min(0).round(1).tolist(), p.max(0).round(1).tolist(), min(m)[0].round(2) if m else None))
                continue
            d, j = min(m)
            free.remove(j)
            far |= d > (2 if i >= len(P) - LEGEND.get(n, 0) else 1)
            worst.append((round(float(d), 3), t, c, p.min(0).round(1).tolist(), p.max(0).round(1).tolist()))
        worst.sort(key=lambda w: -w[0])
        near = [w[0] for w in worst if w[0] < 99]
        T, U = (Counter(s["text"].strip().replace("\u2212", "-") for b in x.get_text("dict")["blocks"] for l in b.get("lines", [])
                        for s in l["spans"] if s["text"].strip()) for x in (A, B))
        I, K = (np.frombuffer((m := x.get_pixmap(dpi=150)).samples, np.uint8).reshape(m.h, m.w, 3).astype(float) for x in (A, B))
        h, w = min(I.shape[0], K.shape[0]), min(I.shape[1], K.shape[1])
        print(f"{n}: size {A.rect.width:.1f} x {A.rect.height:.1f} / {B.rect.width:.1f} x {B.rect.height:.1f}; {len(P)} shapes, "
              f"{missing} without a partner, {len(free)} extra; distance median {np.median(near or [0]):.3f}, largest {max(near or [0]):.3f} pt; "
              f"mean pixel difference {np.abs(I[:h, :w] - K[:h, :w]).mean():.2f}")
        if missing or free or far:
            print("     known:" if n in known else "     DIFFERENT", known.get(n, ""))
            bad += [n] * (n not in known)
        for x in worst[:4]:
            if x[0] > .3:
                print("    ", x)
        if T != U:
            print("     text only in the published file:", dict(T - U), " only in the new one:", dict(U - T))
    print("figures with unexpected differences:", *(bad or ["none"]))
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
