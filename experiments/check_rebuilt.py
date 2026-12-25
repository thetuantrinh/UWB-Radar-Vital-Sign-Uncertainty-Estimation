"""Compare the rebuilt Table III, Fig. rr_curves, Fig. waveforms and Table tab:mech with the published ones.
    python experiments/check_rebuilt.py --new DIR [--published FOLDER]
DIR holds the output of hr_table.py, classical_figures.py and mechanism.py. The figure check needs pymupdf; it reads the drawn
curves and boxes from the PDF files, so it compares numbers, not pictures. ok = equal after rounding to the published digits.
"""
import argparse
import json
import os
import re

import numpy as np

from common import PREVIOUS

HEX = {"novelda": "2a78d6", "umain": "eb6834", "fmcw": "1baf7a"}
FIG5 = ["thermal", "phase_noise", "gain_drift", "body_motion", "vibration_rr", "crop"]
# published values: MAE, share <= 5 bpm, r, within-person r (Table III)
HR = {"constant": (8.29, 42), "p6 window": (9.16, 50), "p6 rec + gate": (7.61, 50), "HRSpecNet": (7.94, 53),
      "enrolment": (5.01, 60, .80, -.02), "control: shrunk to mean": (5.01, 59, .79, -.02), "control: another subject": (5.08, 60, .79, -.01),
      "control: another own recording": (5.01, 60, .80, -.02), "HRSpecNet + prior": (4.61, 68), "rule nested": (4.39, 69, .80, .24),
      "mean of 3": (4.04, 71, .86, .03), "rule with mean of 3": (3.68, 75, .86, .21), "oracle": (3.84, 74)}


def paths(pdf):
    """drawn paths of page 1 as (stroke colour, fill colour, dashed, width, points)"""
    import pymupdf
    rgb = lambda c: "".join(f"{round(255 * v):02x}" for v in c) if c else None
    out = []
    for d in pymupdf.open(pdf)[0].get_drawings():
        p = []
        for i in d["items"]:
            q = [i[1], i[2]] if i[0] == "l" else [i[1], i[4]] if i[0] == "c" else [i[1].tl, i[1].br] if i[0] == "re" else []
            p += [(v.x, v.y) for v in q if not p or (v.x, v.y) != p[-1]]
        out.append((rgb(d["color"]), rgb(d.get("fill")), d["dashes"] not in ("[] 0", None, ""), d["width"] or 0, np.array(p)))
    return out


def scale(pdf, axis, labels, near=None):
    """linear map from page coordinates to data values, from the centres of tick labels"""
    import pymupdf
    w = [s for b in pymupdf.open(pdf)[0].get_text("dict")["blocks"] for l in b.get("lines", []) for s in l["spans"]]
    k = 0 if axis == "x" else 1
    at = []
    for t in labels:
        c = [(s["bbox"][k] + s["bbox"][k + 2]) / 2 for s in w if s["text"].strip() == t and (near is None or near(s["bbox"]))]
        at.append(c[0])
    return np.polyfit(at, [float(t) for t in labels], 1)


def rr(new, pub):
    J = json.load(open(f"{new}/rr_curves.json"))
    f, worst = f"{pub}/figs/rr_curves.pdf", 0
    m = scale(f, "y", ["0", "2", "4", "6"], lambda b: b[0] < 16)
    # the label centre is offset from the tick; the dashed line of the constant gives the offset
    P = paths(f)
    dash = [p[0, 1] for c, _, d, w, p in P if d and len(p) == 2 and np.ptp(p[:, 0]) > 40]
    off = J["constant"] - np.polyval(m, dash[0])
    for r, h in HEX.items():
        L = sorted([p for c, _, d, w, p in P if c == h and not d and len(p) >= 4 and np.ptp(p[:, 0]) > 40], key=lambda p: p[:, 0].min())
        for g, p in zip(FIG5, L):
            e = np.abs(np.polyval(m, p[:, 1]) + off - J[g][r])
            worst = max(worst, e.max())
    n = sum(len(J[g][r]) for g in FIG5 for r in HEX)
    print(f"Fig. rr_curves: {n} points, largest difference to the published curves {worst:.3f} br/min   {'ok' if worst < .02 else 'DIFFERENT'}")


def curve(P, h, x0, x1):
    p = [q for c, _, d, w, q in P if c == h and len(q) > 60 and x0 <= q[:, 0].min() and q[:, 0].max() <= x1][0]
    o = np.argsort(p[:, 0], kind="stable")
    return p[o, 0], -p[o, 1]


def waves(new, pub):
    J, f = json.load(open(f"{new}/waveforms.json")), f"{pub}/figs/waveforms.pdf"
    A, B = paths(f), paths(f"{new}/waveforms.pdf")
    print("Fig. waveforms: r between published and rebuilt curve; |r| printed in the figure; quartiles of the box plots (published | rebuilt)")
    import pymupdf
    text = " ".join(pymupdf.open(f)[0].get_text().split())
    shown = [float(v) for v in re.findall(r"\| ?= ?(0\.\d\d)", text)]
    for i, (r, h) in enumerate((k, HEX[k]) for k in ("fmcw", "novelda", "umain")):
        for j, v in enumerate(("resp", "card")):
            lim = (0, 230) if j == 0 else (230, 382)
            (xa, ya), (xb, yb) = curve(A, h, *lim), curve(B, h, *lim)
            # time axes: both panels span the same seconds, so the axis lines (longest horizontal path) give the map
            ax = [[p for c, _, d, w, p in Q if len(p) == 2 and p[0, 1] == p[1, 1] and np.ptp(p[:, 0]) > 100 and lim[0] <= p[0, 0] <= lim[1]][0] for Q in (A, B)]
            t = np.linspace(.02, .98, 700)
            ya, yb = (np.interp(t, (x - q[:, 0].min()) / np.ptp(q[:, 0]), y) for x, y, q in ((xa, ya, ax[0]), (xb, yb, ax[1])))
            print(f"   {r:8s}{v:5s} curve r = {np.corrcoef(ya, yb)[0, 1]:.4f}   example |r| {shown[2 * i + j]:.2f} | {J[r][v]['example']:.3f}", end="")
            print("   box", boxes(f, v, h), "|", np.round(J[r][v]["box"], 3))
    for v in ("resp", "card"):
        print(f"   null    {v:5s} box", boxes(f, v, None), "|", np.round(J["null"][v]["box"], 3))


def boxes(pdf, v, h):
    top = (lambda y: y < 128) if v == "resp" else (lambda y: 150 < y < 243)
    P = [p for p in paths(pdf) if p[4].size and p[4][:, 0].min() > 410 and top(p[4][:, 1].mean())]
    axis = max((p[4] for p in P if len(p[4]) == 2 and p[4][0, 1] == p[4][1, 1]), key=lambda q: np.ptp(q[:, 0]))
    x = lambda a: (a - axis[:, 0].min()) / np.ptp(axis[:, 0])
    b = [p[4] for p in P if p[1] and np.ptp(p[4][:, 0]) > 5 and np.ptp(p[4][:, 1]) > 5 and np.ptp(p[4][:, 1]) < 30
         and (p[1] == h if h else p[1] not in HEX.values() and p[1] != "ffffff")]
    if not b:
        return "not found"
    b = b[0]
    med = [q[4][0, 0] for q in P if len(q[4]) == 2 and abs(q[4][0, 0] - q[4][1, 0]) < .01 and b[:, 1].min() - 1 < q[4][:, 1].mean() < b[:, 1].max() + 1
           and np.ptp(q[4][:, 1]) > .8 * np.ptp(b[:, 1]) and b[:, 0].min() + .01 < q[4][0, 0] < b[:, 0].max() - .01]
    return np.round([x(b[:, 0].min()), x(med[0]) if med else np.nan, x(b[:, 0].max())], 3)


def hr(new):
    J, bad = json.load(open(f"{new}/hr_table.json")), 0
    print("Table III: published | rebuilt (MAE, share within 5 bpm, r, within-person r)")
    for k, p in HR.items():
        x = [J[k]["mae"], J[k]["le5"], J[k].get("r"), J[k].get("r_within")][:len(p)]
        ok = all(abs(a - b) <= u for a, b, u in zip(p, x, (.0051, .51, .0051, .0051)))
        bad += not ok
        d = J[k].get("draws")
        inside = d and all(d[n][0] - u <= a <= d[n][1] + u for a, n, u in zip(p, ("mae", "le5", "r", "r_within"), (.0051, .51, .0051, .0051)))
        print(f"   {k:30s} {' '.join(f'{v:g}' for v in p):18s} | {x[0]:.3f} {x[1]:.1f}" + "".join(f" {v:.3f}" for v in x[2:])
              + ("   ok" if ok else "   within the spread of random draws" if inside else "   DIFFERENT"))
    print(f"   {len(HR) - bad} of {len(HR)} rows equal")


def mech(new, pub):
    T = [re.findall(r"[-+]?\d+\.\d\d", l.split("&", 1)[1]) for l in open(f"{pub}/supp_tables/r5_mech.tex") if l.count("&") in (4, 5) and re.search(r"& [-+\d]", l)]
    N = [re.findall(r"[-+]?\d+\.\d\d", l.split("&", 1)[1]) for l in open(f"{new}/mech.tex") if "&" in l]
    name = [l.split("&")[0].strip() for l in open(f"{new}/mech.tex") if "&" in l]
    print("Table tab:mech: published | rebuilt")
    for n, a, b in zip(name, T, N):
        print(f"   {n:24s} {' '.join(a):32s} | {' '.join(b)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--published", default=PREVIOUS)
    a = ap.parse_args()
    if os.path.exists(f"{a.new}/hr_table.json"):
        hr(a.new)
    if os.path.exists(f"{a.new}/rr_curves.json"):
        rr(a.new, a.published)
    if os.path.exists(f"{a.new}/waveforms.json"):
        waves(a.new, a.published)
    if os.path.exists(f"{a.new}/mech.tex"):
        mech(a.new, a.published)
