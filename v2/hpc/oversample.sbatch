#!/bin/bash -l
#SBATCH --job-name=cp2-exp3
#SBATCH --account=fet_student
#SBATCH --partition=gpu-4c-l4-1g,gpu-8c-l4-1g
#SBATCH --gpus=1
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --output=/home/user/%u/CP2/environment/hpc_logs/%x_%j.out
#
# CP2 v2 on SACF, Exp 3 (oversampling control for Exp 2a): v2/oversample_v2.py on one L4 GPU.
# Exp 3 = A3, plateau, the Exp 1 / Exp 2a settings, plus one copy of every real training image of grades 1, 3 and 4
# (550 rows, the counts Exp 2a added as synthetic images). Both L4 partitions have the same GPU; the number of CPU
# worker processes changes the speed, not the results (worker = serial, bit for bit, checked in the smoke).
#
#   smoke                  technical checks (about 5-10 minutes); formal training needs its PASS
#   train                  one formal Exp 3 run (needs the smoke PASS)
#   train <run>/last.pt    continue an Exp 3 run that a job ended before it finished
#
# Submit from the login node (smoke first; the training starts only if the smoke job succeeds):
#   S=$(sbatch --parsable --job-name=a3-exp3-smoke --time=00:40:00 ~/CP2/v2/hpc/oversample.sbatch smoke)
#   sbatch --job-name=a3-exp3 --dependency=afterok:$S ~/CP2/v2/hpc/oversample.sbatch train
# Progress and the exact command to continue a run:  ~/envs/cp2/bin/python ~/CP2/v2/status_v2.py
set -uo pipefail
USAGE="usage: sbatch [--job-name=NAME] oversample.sbatch <smoke | train [<run>/last.pt]>"
MODE="${1:?$USAGE}"
RESUME="${2:-}"
PROJECT="${CP2_ROOT:-$HOME/CP2}"
PY="${CP2_PY:-$HOME/envs/cp2/bin/python}"
DEVICE="${CP2_DEVICE:-cuda}"
echo "Node $(hostname) | partition ${SLURM_JOB_PARTITION:-none} | job ${SLURM_JOB_ID:-none} | Exp 3 $MODE | resume: ${RESUME:-no} | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 || echo "nvidia-smi not available"
[ -x "$PY" ] || { echo "EXP 3 JOB STOPPED | Python environment not found: $PY"; exit 1; }
cd "$PROJECT" || { echo "EXP 3 JOB STOPPED | project folder not found: $PROJECT"; exit 1; }
case "$MODE" in
  smoke)
    [ -z "$RESUME" ] || { echo "EXP 3 JOB STOPPED | smoke takes no second argument: $RESUME"; exit 1; }
    exec "$PY" v2/oversample_v2.py --scheduler plateau --device "$DEVICE" ;;
  train)
    if [ -z "$RESUME" ]; then
      exec "$PY" v2/oversample_v2.py --mode train --variant A3 --scheduler plateau --device "$DEVICE"
    fi
    case "$RESUME" in *last.pt) ;; *) echo "EXP 3 JOB STOPPED | the second argument must be a <run>/last.pt: $RESUME"; exit 1 ;; esac
    if [ -f "$(dirname "$RESUME")/training_summary_v2.json" ]; then
      echo "EXP 3 JOB | nothing to do: $(dirname "$RESUME") has already finished"; exit 0
    fi
    exec "$PY" v2/oversample_v2.py --mode train --variant A3 --scheduler plateau --device "$DEVICE" --resume "$RESUME" ;;
  *) echo "EXP 3 JOB STOPPED | $USAGE"; exit 1 ;;
esac
