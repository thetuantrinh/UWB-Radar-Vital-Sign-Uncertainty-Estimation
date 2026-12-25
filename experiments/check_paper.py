"""Is every table row written by the scripts printed in the paper?  (CPU, 1 s)
    python experiments/check_paper.py --new DIR [--paper FOLDER]
Takes each row (text up to \\\\) of DIR/*.tex and looks for it in manuscript.tex, supplementary.tex and supp_tables/; colour marks,
bold, italics, rules and spaces are ignored. Rows that are not in the paper are listed. Exit code 1 if there are any.
"""
import argparse
import glob
import os
import re
import sys

from common import PAPER


def rows(t):
    t = re.sub(r"(?<!\\)%.*", "", t)
    for _ in range(3):
        t = re.sub(r"\\(?:rev|textbf|emph)\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}", r"\1", t)
    t = re.sub(r"\\(top|mid|bottom)rule|\\cmidrule(\([^)]*\))?\{[^}]*\}|\\addlinespace(\[[^\]]*\])?|\\revcolor|\\(begin|end)\{tabular\*?\}(\{\\\w+\})?"
               r"(\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\})?", " ", t)
    return [re.sub(r"\s+", "", r) for r in re.split(r"\\\\(?:\[[^\]]*\])?", t) if "&" in r]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--paper", default=PAPER)
    a = ap.parse_args()
    paper = {r for f in glob.glob(f"{a.paper}/*.tex") + glob.glob(f"{a.paper}/supp_tables/*.tex") for r in rows(open(f).read())}
    text = re.sub(r"\s+", "", "".join(paper))
    bad = n = m = 0
    for f in sorted(glob.glob(f"{a.new}/*.tex")):
        name, R = os.path.basename(f)[:-4], rows(open(f).read())
        lost = [r for r in R if r not in paper and r not in text]
        n, m = n + len(R), m + len(lost)
        print(f"{name:20s} {len(R) - len(lost):3d} of {len(R):3d} rows printed in the paper")
        if lost:
            bad += 1
            for r in lost[:6]:
                print("      not in the paper:", r[:170])
    print(f"total: {n - m} of {n} rows; files with such rows: {bad}")
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
