#!/usr/bin/env bash
# Rebuilds the tables and figures of the paper (revision R2) and compares them with the manuscript.
#
#   bash scripts/reproduce_all.sh [OUT]            saved predictions and stored noise draws, CPU, about 5 min
#   bash scripts/reproduce_all.sh [OUT] --full     also simulates every noise draw again, CPU, several hours
#   bash scripts/reproduce_all.sh [OUT] --train    also trains the 30 networks again, GPU, about 3 h (needs an empty R2_OUT)
#
# OUT (default: reproduce_out) receives new/ (tables, figures, numbers), logs/ and paper/ (PDF files). Nothing in results/, data/ or the
# manuscript folder is changed. Finished parts of --full and --train are kept in R2_CACHE and R2_OUT, so a stopped run continues.
# Files from the release archives are put in place by scripts/unpack_release.py.
# Every step is reported as ok, FAILED or skipped; the exit code is 1 if a step failed. Steps whose data are not on this computer (IQ windows,
# predictions, heart-rate spectra, LaTeX source) are skipped.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."
OUT=reproduce_out FULL=0 TRAIN=0
for a in "$@"; do case $a in --full) FULL=1 ;; --train) TRAIN=1 ;; -h|--help) sed -n '2,12p' "$0"; exit 0 ;; -*) echo "unknown option $a"; exit 2 ;; *) OUT=$a ;; esac; done
PAPER=JERM-Manuscript-R2/Manuscript-R2; [ -d $PAPER ] || PAPER=reference/paper
IQ=0 PRED=0 HR=0 REC=0
[ -e data/windows.npz ] && [ -e results/survey_novelda_best.npz ] && REC=1
[ -e data/novelda_w40_s2.npz ] && [ -e data/novelda_w40_s2_best.npz ] && IQ=1
[ -e results/networks/none/novelda_f0/pred.npz ] && PRED=1
[ -e data/hr_best_w40_s2.npz ] && HR=1
[ $REC = 1 ] || PRED=0 HR=0                                     # both need the window labels
[ $FULL$TRAIN = 00 ] || [ $IQ = 1 ] || { echo "--full and --train need the IQ windows (data/<radar>_w40_s2.npz and _best.npz)"; exit 2; }
[ $TRAIN = 0 ] || PRED=1
python3 -c "import torch, scipy, matplotlib, sklearn" || { echo "install the packages first: pip install -r requirements.txt"; exit 2; }
[ $TRAIN = 0 ] || [ -n "${R2_OUT:-}" ] || { echo "--train: set R2_OUT to a new folder, so that the published networks are not touched"; exit 2; }
mkdir -p "$OUT/new" "$OUT/logs" && OUT=$(cd "$OUT" && pwd) || exit 2
export R2_CACHE=${R2_CACHE:-/tmp/radarnoise_r2_cache} OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MPLBACKEND=Agg
N=$OUT/new R=experiments STATE=$OUT/logs/state.txt
: > "$STATE"

run() {                                                          # run NAME COMMAND...: output goes to logs/NAME.log
    local n=$1 t=$SECONDS s=ok; shift
    "$@" > "$OUT/logs/$n.log" 2>&1 || s=FAILED
    printf '  %-24s %-7s %4d s\n' "$n" $s $((SECONDS - t)) | tee -a "$STATE"
}
skip() { printf '  %-24s skipped (%s)\n' "$1" "$2" | tee -a "$STATE"; }

NOIQ="no IQ windows in data/" NOPRED="no predictions in results/networks" NOHR="no data/hr_best_w40_s2.npz" NOREC="no participant records, see data/README.md"
[ $REC = 1 ] || NOPRED=$NOREC NOHR=$NOREC

echo "1. Signal processing: demodulation, 17 degradations, estimators"
{ run pipeline_novelda python3 scripts/check_pipeline.py novelda; run pipeline_fmcw python3 scripts/check_pipeline.py fmcw; } &
{ run quickstart python3 examples/quickstart.py --radar novelda --data "data/{radar}_w40_s2_best.npz"
  run check_demod python3 scripts/check_demod.py
  if [ $IQ = 1 ]; then run validate_motion python3 -m scripts.validate_motion novelda; else skip validate_motion "$NOIQ"; fi
  run pipeline_umain python3 scripts/check_pipeline.py umain; } & wait

echo "2. Networks"
if [ $TRAIN = 1 ]; then
    mkdir -p "$R2_OUT/summary"
    run train python3 $R/run_all.py                              # ends with metrics.py
    run paper_numbers python3 $R/paper_numbers.py &
    run exact_intervals python3 $R/exact_intervals.py & wait
    run leakage_novelda python3 $R/leakage.py --radar novelda & run leakage_umain python3 $R/leakage.py --radar umain & wait
elif [ $PRED = 1 ]; then skip train "saved predictions in results/networks; use --train"; else skip train "$NOPRED"; fi
if [ $REC = 1 ]; then run prepare python3 $R/prepare.py meta; else skip prepare "$NOREC"; fi #                          # window list and labels, read by the next steps

echo "3. New noise draws"
cp results/rebuilt/draws/mech_*.json results/rebuilt/snr_*.json results/rebuilt/classical/drift_fmcw.json "$N"
if [ $FULL = 1 ]; then
    rm -f "$N"/mech_*.json "$N"/snr_*.json "$N"/drift_fmcw.json
    draws() { for k in seeds body paired clutter; do python3 $R/classical_draws.py --run "$1" --set $k || return 1; done; }
    mech() { for d in 0 1 2 3 4 5; do python3 $R/mechanism.py --out "$N" --run "$@" --draw $d || return 1; done; }
    run draws_novelda draws novelda & run draws_umain draws umain & wait
    run draws_fmcw draws fmcw & run mech_novelda mech novelda --column native thermal10 thermal5 clutter16 & wait
    run mech_umain mech umain & run drift python3 $R/classical_draws.py --run fmcw --set drift --out "$N" & wait
    run native_snr python3 $R/mechanism.py --out "$N" --run snr
else skip simulation "stored window errors; use --full"; fi

echo "4. Tables and figures"
if [ $PRED = 1 ]; then run tables python3 $R/tables.py --out "$N" --cache "$OUT/data.pkl"; else skip tables "$NOPRED"; fi &
if [ $HR = 1 ]; then run hr_table python3 $R/hr_table.py --out "$N"; else skip hr_table "$NOHR"; fi & wait
if [ $PRED = 1 ]; then run figures python3 $R/figures.py --out "$N" --cache "$OUT/data.pkl"; else skip figures "$NOPRED"; fi &
if [ $REC = 1 ]; then run classical_tables python3 $R/classical_tables.py --out "$N"; else skip classical_tables "$NOREC"; fi & wait
if [ $REC = 1 ]; then run classical_draws python3 $R/classical_draws.py --table --out "$N"; else skip classical_draws "$NOREC"; fi &
A="rr_curves" B="heatmap_delta"
[ $IQ = 0 ] && skip "waveforms, dataset," "$NOIQ" && skip "gallery, eta_collapse" "$NOIQ" || { A="$A waveforms" B="$B dataset noise_gallery eta_collapse"; }
[ $HR = 0 ] && skip hr_person "$NOHR" || B="$B hr_person"
if [ $REC = 1 ]; then run classical_figures python3 $R/classical_figures.py --out "$N" --only $A; else skip classical_figures "$NOREC"; fi & wait
if [ $REC = 1 ]; then run extra_figures python3 $R/extra_figures.py --out "$N" --only $B; else skip extra_figures "$NOREC"; fi &
run mechanism python3 $R/mechanism.py --out "$N" --table & wait

echo "5. Comparison with the paper"
run check_paper python3 $R/check_paper.py --new "$N" --paper $PAPER
tail -1 "$OUT/logs/check_paper.log" | sed 's/^/     /'
if ! ls "$N"/*.pdf > /dev/null 2>&1; then skip check_figures "no figure was rebuilt"
elif python3 -c "import pymupdf" 2> /dev/null; then
    run check_figures python3 $R/check_extra.py --new "$N" --published $PAPER/figs --only $(cd "$N" && ls *.pdf | sed 's/\.pdf$//')
    tail -1 "$OUT/logs/check_figures.log" | sed 's/^/     /'
    run check_rebuilt python3 $R/check_rebuilt.py --new "$N"
else skip check_figures "pip install pymupdf"; fi

echo "6. PDF files (from a copy of the LaTeX source)"
if [ ! -e $PAPER/manuscript.tex ]; then skip latex "the LaTeX source of the paper is not part of the repository"
elif command -v pdflatex > /dev/null; then
    latex() {                                                    # the two files refer to each other: compile alternately
        rm -rf "$OUT/paper" && cp -r $PAPER "$OUT/paper" && cd "$OUT/paper" && rm -f ./*.pdf || return 1
        for i in 1 2 3; do for f in supplementary manuscript; do for j in 1 2; do pdflatex -interaction=nonstopmode $f.tex > /dev/null; done; done; done
        for f in manuscript supplementary; do
            echo "$f: $(grep -c '^!' $f.log) errors, $(grep -c 'undefined' $f.log) undefined, $(grep -o 'Output written.*pages' $f.log)"
            [ -s $f.pdf ] && ! grep -q '^!\|undefined' $f.log || return 1
        done
    }
    run latex latex
    sed 's/^/     /' "$OUT/logs/latex.log"
else skip latex "pdflatex not found"; fi

echo
if grep -q FAILED "$STATE"; then echo "FAILED steps (see $OUT/logs):"; grep FAILED "$STATE"; exit 1; fi
echo "All steps finished; $(grep -c skipped "$STATE") skipped. Results: $N"
