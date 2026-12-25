# Experiments of the paper

Run from the repository folder; `scripts/reproduce_all.sh` calls these scripts in the right order. Options are in the header of each file.

| Step | Scripts |
|---|---|
| Inputs | `prepare.py` |
| Training and prediction | `run_all.py` (starts `train.py`, `evaluate.py` and `metrics.py`) |
| Numbers | `paper_numbers.py`, `exact_intervals.py`, `leakage.py`, `mechanism.py`, `classical_draws.py` |
| Tables | `tables.py`, `classical_tables.py`, `hr_table.py` |
| Figures | `figures.py`, `classical_figures.py`, `extra_figures.py` |
| Comparison with the printed paper | `check_paper.py`, `check_extra.py`, `check_rebuilt.py` |
| Shared code | `common.py`, `tabledata.py` |

`R2_OUT` changes the folder of the networks (default `results/networks`), `R2_CACHE` that of temporary files.
