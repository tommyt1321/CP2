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
# Third argument (optional):
#   .../last.pt    continue that run (an Exp 2 run keeps the synthetic manifest stored in its configuration)
#   .../xxx.csv    Exp 2: add the synthetic training images of this manifest (needs a smoke with the same manifest,
#                  see smoke.sbatch)
#
# Submit from the login node:
#   sbatch --job-name=a3-plateau ~/CP2/v2/hpc/train.sbatch A3 plateau
#   sbatch --job-name=a3-exp2    ~/CP2/v2/hpc/train.sbatch A3 plateau environment/synthesis_v2/<folder>/manifest.csv
# Progress and the exact command to continue a run:  ~/envs/cp2/bin/python ~/CP2/v2/status_v2.py
#   sbatch --job-name=a3-plateau ~/CP2/v2/hpc/train.sbatch A3 plateau environment/data_audit/training_v2/<run>/last.pt
set -uo pipefail
USAGE="usage: sbatch [--job-name=NAME] train.sbatch <A0|A1|A2|A3> <cosine|plateau> [<run>/last.pt | <synthetic manifest>.csv]"
VARIANT="${1:?$USAGE}"
SCHED="${2:?$USAGE}"
EXTRA="${3:-}"
RESUME=""
MANIFEST=""
case "$EXTRA" in
  "") ;;
  *.pt) RESUME="$EXTRA" ;;
  *.csv) MANIFEST="$EXTRA" ;;
  *) echo "TRAIN JOB STOPPED | the third argument must be a last.pt (continue a run) or a .csv synthetic manifest: $EXTRA"; exit 1 ;;
esac
PROJECT="${CP2_ROOT:-$HOME/CP2}"
PY="${CP2_PY:-$HOME/envs/cp2/bin/python}"
DEVICE="${CP2_DEVICE:-cuda}"
if [ -n "$MANIFEST" ]; then SYN="$MANIFEST"; elif [ -n "$RESUME" ]; then SYN="as stored in the run"; else SYN="none"; fi
echo "Node $(hostname) | partition ${SLURM_JOB_PARTITION:-none} | job ${SLURM_JOB_ID:-none} | $VARIANT $SCHED | resume: ${RESUME:-no} | synthetic manifest: $SYN | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 || echo "nvidia-smi not available"
[ -x "$PY" ] || { echo "TRAIN JOB STOPPED | Python environment not found: $PY"; exit 1; }
cd "$PROJECT" || { echo "TRAIN JOB STOPPED | project folder not found: $PROJECT"; exit 1; }
if [ -n "$RESUME" ]; then
  if [ -f "$(dirname "$RESUME")/training_summary_v2.json" ]; then
    echo "TRAIN JOB | nothing to do: $(dirname "$RESUME") has already finished"; exit 0
  fi
  exec "$PY" v2/train_v2.py --mode train --variant "$VARIANT" --scheduler "$SCHED" --device "$DEVICE" --resume "$RESUME"
fi
if [ -n "$MANIFEST" ]; then
  [ -f "$MANIFEST" ] || { echo "TRAIN JOB STOPPED | synthetic manifest not found: $MANIFEST"; exit 1; }
  exec "$PY" v2/train_v2.py --mode train --variant "$VARIANT" --scheduler "$SCHED" --device "$DEVICE" --synthetic-manifest "$MANIFEST"
fi
exec "$PY" v2/train_v2.py --mode train --variant "$VARIANT" --scheduler "$SCHED" --device "$DEVICE"
