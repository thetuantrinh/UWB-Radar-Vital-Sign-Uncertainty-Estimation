# Printed tables and figures

Used by `scripts/reproduce_all.sh` for the comparison; not needed to use the code.

- `paper/`: tables (LaTeX) and figures of the revised paper. `check_paper.py` looks for every rebuilt table row here, and `check_extra.py`
  compares the drawn shapes of the figures.
- `previous/`: files of the previous version. `tables.py` takes unchanged rows and captions from here, and `figures.py` the panels of
  Figs. 1 and S4 for which no script exists.
