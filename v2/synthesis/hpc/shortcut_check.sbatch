#!/bin/bash -l
#SBATCH --job-name=cp2-shortcut
#SBATCH --account=fet_student
#SBATCH --partition=gpu-8c-l4-1g,gpu-4c-l4-1g
#SBATCH --gpus=1
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=/home/user/%u/CP2/environment/hpc_logs/%x_%j.out
#
# CP2 synthesis on SACF: shortcut check for Exp 2a (shortcut_check.py; the rule is in its docstring, fixed 18 Dec 2026).
# Exp1_A3, Exp2a_A3 and Exp3_A3 grade the 300 grade-2 images of the img2img check (job 9465), prepared like the Exp 2a
# synthetic training images, and the 100 real source images. About 10 min.
# Partitions: 8 or 4 CPU cores (the superpixels are computed on the CPU; 2 cores would be several times slower).
#
# usage: sbatch ~/CP2/v2/synthesis/hpc/shortcut_check.sbatch [check folder relative to ~/CP2]
#        default check folder: environment/synthesis_v2/img2img_check/check_9465
set -uo pipefail
USAGE="usage: sbatch shortcut_check.sbatch [check folder relative to ~/CP2]"
[ $# -le 1 ] || { echo "$USAGE"; exit 1; }
CHECK="${1:-environment/synthesis_v2/img2img_check/check_9465}"
PROJECT="${CP2_ROOT:-$HOME/CP2}"
CP2_PY="${CP2_PY:-$HOME/envs/cp2/bin/python}"
DEVICE="${GRADE_CHECK_DEVICE:-cuda}"
OUT="environment/synthesis_v2/shortcut_check/shortcut_${SLURM_JOB_ID:-$(date -u +%Y%m%d_%H%M%S)}"
stop() { echo "SHORTCUT CHECK STOPPED | $*"; exit 1; }
echo "Node $(hostname) | partition ${SLURM_JOB_PARTITION:-none} | job ${SLURM_JOB_ID:-none} | check $CHECK | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 || echo "nvidia-smi not available"
cd "$PROJECT" || stop "project folder not found: $PROJECT"
[ -x "$CP2_PY" ] || stop "classifier environment not found: $CP2_PY"
[ -f "$CHECK/generated.csv" ] && [ -f "$CHECK/generate_summary.json" ] || stop "check folder missing or incomplete: $CHECK"
START=$(date +%s)
"$CP2_PY" "$PROJECT/v2/synthesis/shortcut_check.py" --check "$CHECK" --out "$OUT" --device "$DEVICE" || stop "check failed"
echo "Time: $(( ($(date +%s) - START) / 60 )) min"
echo "SHORTCUT CHECK JOB DONE | $PROJECT/$OUT | $(date)"
