#!/bin/bash -l
#SBATCH --job-name=cp2-border-diag
#SBATCH --account=fet_student
#SBATCH --partition=cpu-8c-cmp
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=/home/user/%u/CP2/environment/hpc_logs/%x_%j.out
#
# CP2 synthesis on SACF: corner statistics of the Exp 2 pools and the real training images (border_diag.py), to see
# why the filter job of 11 Dec rejected most text-to-image images on the border check. CPU only; reads images and
# writes a CSV, a JSON and one JPG sheet. Nothing is changed.
#
# usage: sbatch ~/CP2/v2/synthesis/hpc/border_diag.sbatch <pool folder> [<pool folder> ...]   (relative to ~/CP2)
set -uo pipefail
[ $# -ge 1 ] || { echo "usage: sbatch border_diag.sbatch <pool folder> [...]"; exit 1; }
PROJECT="${CP2_ROOT:-$HOME/CP2}"
PY="${CP2_PY:-$HOME/envs/cp2/bin/python}"
cd "$PROJECT" || { echo "BORDER DIAGNOSIS STOPPED | project folder not found: $PROJECT"; exit 1; }
[ -x "$PY" ] || { echo "BORDER DIAGNOSIS STOPPED | Python environment not found: $PY"; exit 1; }
for p in "$@"; do [ -f "$p/generated.csv" ] || { echo "BORDER DIAGNOSIS STOPPED | pool not found: $p"; exit 1; }; done
OUT="environment/synthesis_v2/border_diag/diag_${SLURM_JOB_ID:-$(date -u +%Y%m%d_%H%M%S)}"
echo "Node $(hostname) | job ${SLURM_JOB_ID:-none} | CPUs $(nproc) | $(date)"
exec "$PY" v2/synthesis/border_diag.py --pools "$@" --out "$OUT" --root "$PROJECT"
