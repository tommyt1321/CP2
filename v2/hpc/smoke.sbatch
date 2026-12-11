#!/bin/bash -l
#SBATCH --job-name=cp2-smoke
#SBATCH --account=fet_student
#SBATCH --partition=gpu-4c-l4-1g
#SBATCH --gpus=1
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH --output=/home/user/%u/CP2/environment/hpc_logs/%x_%j.out
#
# CP2 v2 on SACF: one smoke check (v2/train_v2.py, default mode smoke) on the GPU type of the formal runs.
# Formal training needs a smoke PASS with the same settings, scheduler, code, data, library versions and
# device type; for Exp 2 also the same synthetic manifest. Reads no validation or test images.
# A smoke took about 5 minutes on gpu-4c-l4-1g; the 30-minute limit caps the cost.
#
# Submit from the login node:
#   sbatch ~/CP2/v2/hpc/smoke.sbatch plateau                                                      # real images only
#   sbatch ~/CP2/v2/hpc/smoke.sbatch plateau environment/synthesis_v2/<folder>/manifest.csv       # Exp 2
# The log must end with "V2 SMOKE CHECK: PASS"; with a manifest it also shows a "Synthetic training images" line.
set -uo pipefail
USAGE="usage: sbatch smoke.sbatch <cosine|plateau> [<synthetic manifest>.csv]"
SCHED="${1:?$USAGE}"
MANIFEST="${2:-}"
PROJECT="${CP2_ROOT:-$HOME/CP2}"
PY="${CP2_PY:-$HOME/envs/cp2/bin/python}"
DEVICE="${CP2_DEVICE:-cuda}"
echo "Node $(hostname) | partition ${SLURM_JOB_PARTITION:-none} | job ${SLURM_JOB_ID:-none} | smoke $SCHED | synthetic manifest: ${MANIFEST:-none} | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 || echo "nvidia-smi not available"
[ -x "$PY" ] || { echo "SMOKE JOB STOPPED | Python environment not found: $PY"; exit 1; }
cd "$PROJECT" || { echo "SMOKE JOB STOPPED | project folder not found: $PROJECT"; exit 1; }
if [ -n "$MANIFEST" ]; then
  case "$MANIFEST" in *.csv) ;; *) echo "SMOKE JOB STOPPED | the second argument must be a .csv synthetic manifest: $MANIFEST"; exit 1 ;; esac
  [ -f "$MANIFEST" ] || { echo "SMOKE JOB STOPPED | synthetic manifest not found: $MANIFEST"; exit 1; }
  exec "$PY" v2/train_v2.py --scheduler "$SCHED" --device "$DEVICE" --synthetic-manifest "$MANIFEST"
fi
exec "$PY" v2/train_v2.py --scheduler "$SCHED" --device "$DEVICE"
