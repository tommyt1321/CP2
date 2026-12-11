#!/bin/bash -l
#SBATCH --job-name=cp2-check-sheet
#SBATCH --account=fet_student
#SBATCH --partition=cpu-8c-cmp
#SBATCH --mem=0
#SBATCH --time=00:15:00
#SBATCH --output=/home/user/%u/CP2/environment/hpc_logs/%x_%j.out
#
# CP2 synthesis on SACF: contact sheets of a graded check, grouped by the ensemble's predicted grade, for a visual
# check (check_sheet.py). CPU only; it only reads images and writes small JPG files.
# Default (11 Dec, job 9426): grade 4 step 1500 predicted 4 vs 0; grade 3 step 1000 predicted 3 vs 2; grade 2 step
# 1000 predicted 2 vs 0; grade 1 step 1000 predicted 1 vs 0.
#
# usage: sbatch ~/CP2/v2/synthesis/hpc/check_sheet.sbatch [check folder, default environment/synthesis_v2/grade_check/check_9426]
set -uo pipefail
PROJECT="${CP2_ROOT:-$HOME/CP2}"
PY="${CP2_PY:-$HOME/envs/cp2/bin/python}"
CHECK="${1:-environment/synthesis_v2/grade_check/check_9426}"
cd "$PROJECT" || { echo "SHEETS STOPPED | project folder not found: $PROJECT"; exit 1; }
[ -x "$PY" ] || { echo "SHEETS STOPPED | Python environment not found: $PY"; exit 1; }
echo "Node $(hostname) | job ${SLURM_JOB_ID:-none} | $CHECK | $(date)"
exec "$PY" v2/synthesis/check_sheet.py --check "$CHECK" --out "$CHECK/sheets" \
  --panel 4:1500:4,0 --panel 3:1000:3,2 --panel 2:1000:2,0 --panel 1:1000:1,0
