#!/bin/bash -l
#SBATCH --job-name=cp2-review-sheets
#SBATCH --account=fet_student
#SBATCH --partition=cpu-8c-cmp
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH --output=/home/user/%u/CP2/environment/hpc_logs/%x_%j.out
#
# CP2 synthesis on SACF: numbered contact sheets of the kept images of a filter run (review_sheets.py), for the visual
# review before training. CPU only; reads the filter output and the pools, writes JPG sheets and review_index.csv.
#
# usage: sbatch ~/CP2/v2/synthesis/hpc/review_sheets.sbatch <final folder> <grade=N,...>   (folder relative to ~/CP2)
#   e.g. sbatch ~/CP2/v2/synthesis/hpc/review_sheets.sbatch environment/synthesis_v2/final/final_9480 1=240,3=192,4=333
set -uo pipefail
USAGE="usage: sbatch review_sheets.sbatch <final folder> <grade=N,...>"
FINAL="${1:?$USAGE}"; COUNTS="${2:?$USAGE}"
PROJECT="${CP2_ROOT:-$HOME/CP2}"
PY="${CP2_PY:-$HOME/envs/cp2/bin/python}"
cd "$PROJECT" || { echo "REVIEW SHEETS STOPPED | project folder not found: $PROJECT"; exit 1; }
[ -f "$FINAL/pool_decisions.csv" ] || { echo "REVIEW SHEETS STOPPED | no pool_decisions.csv in $FINAL"; exit 1; }
OUT="environment/synthesis_v2/review/review_${SLURM_JOB_ID:-$(date -u +%Y%m%d_%H%M%S)}"
echo "Node $(hostname) | job ${SLURM_JOB_ID:-none} | $FINAL | $COUNTS | $(date)"
exec "$PY" v2/synthesis/review_sheets.py --final "$FINAL" --counts "$COUNTS" --out "$OUT" --root "$PROJECT"
