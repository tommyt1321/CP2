#!/bin/bash -l
#SBATCH --job-name=cp2-train
#SBATCH --account=fet_student
#SBATCH --partition=gpu-4c-l4-1g
#SBATCH --gpus=1
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --output=/home/user/%u/CP2/environment/hpc_logs/%x_%j.out
#
# CP2 v2 on SACF: one formal training run (v2/train_v2.py --mode train) on one L4 GPU.
# Every v2 classifier run uses this partition (gpu-4c-l4-1g) so the runs stay comparable.
# Undergraduates may run a job for at most 24 hours. train_v2.py saves last.pt after every
# epoch; a run that is not finished when the job ends can continue in a new job (third argument).
#
# Submit from the login node:
#   sbatch --job-name=a3-cosine  ~/CP2/v2/hpc/train.sbatch A3 cosine
#   sbatch --job-name=a3-plateau ~/CP2/v2/hpc/train.sbatch A3 plateau
# Progress and the exact command to continue a run:  ~/envs/cp2/bin/python ~/CP2/v2/status_v2.py
#   sbatch --job-name=a3-cosine  ~/CP2/v2/hpc/train.sbatch A3 cosine environment/data_audit/training_v2/<run>/last.pt
set -uo pipefail
USAGE="usage: sbatch [--job-name=NAME] train.sbatch <A0|A1|A2|A3> <cosine|plateau> [environment/data_audit/training_v2/<run>/last.pt]"
VARIANT="${1:?$USAGE}"
SCHED="${2:?$USAGE}"
RESUME="${3:-}"
PROJECT="${CP2_ROOT:-$HOME/CP2}"
PY="${CP2_PY:-$HOME/envs/cp2/bin/python}"
DEVICE="${CP2_DEVICE:-cuda}"
echo "Node $(hostname) | partition ${SLURM_JOB_PARTITION:-none} | job ${SLURM_JOB_ID:-none} | $VARIANT $SCHED | resume: ${RESUME:-no} | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 || echo "nvidia-smi not available"
[ -x "$PY" ] || { echo "TRAIN JOB STOPPED | Python environment not found: $PY"; exit 1; }
cd "$PROJECT" || { echo "TRAIN JOB STOPPED | project folder not found: $PROJECT"; exit 1; }
if [ -n "$RESUME" ]; then
  if [ -f "$(dirname "$RESUME")/training_summary_v2.json" ]; then
    echo "TRAIN JOB | nothing to do: $(dirname "$RESUME") has already finished"; exit 0
  fi
  exec "$PY" v2/train_v2.py --mode train --variant "$VARIANT" --scheduler "$SCHED" --device "$DEVICE" --resume "$RESUME"
fi
exec "$PY" v2/train_v2.py --mode train --variant "$VARIANT" --scheduler "$SCHED" --device "$DEVICE"
