#!/bin/bash -l
#SBATCH --job-name=cp2-eval-exp3
#SBATCH --account=fet_student
#SBATCH --partition=gpu-4c-l4-1g,gpu-8c-l4-1g
#SBATCH --gpus=1
#SBATCH --mem=0
#SBATCH --time=01:30:00
#SBATCH --output=/home/user/%u/CP2/environment/hpc_logs/%x_%j.out
#
# CP2 v2 on SACF, Exp 3: v2/evaluate_exp3_v2.py on one L4 GPU (the GPU type of the accepted v2 evaluation; the script
# refuses another GPU type). Exp3_A3 on validation (reproduction), APTOS test and IDRiD; Exp1_A3 and Exp2a_A3 from the
# accepted v2 evaluation; paired bootstraps and the 4 Dec 2026 rule. The IDRiD files are already in ~/CP2 (step 6).
#
#   sbatch ~/CP2/v2/hpc/evaluate_exp3.sbatch                       # the only finished Exp 3 run
#   sbatch ~/CP2/v2/hpc/evaluate_exp3.sbatch run_YYYYMMDD_...      # name the Exp 3 run
#   sbatch --dependency=afterok:<training job> ~/CP2/v2/hpc/evaluate_exp3.sbatch    # start when the training job succeeds
# Result: ~/CP2/environment/data_audit/evaluation_v2/exp3_*/ and exp3_*_results.tar next to it (download the .tar).
set -uo pipefail
RUN="${1:-}"
PROJECT="${CP2_ROOT:-$HOME/CP2}"
PY="${CP2_PY:-$HOME/envs/cp2/bin/python}"
DEVICE="${CP2_DEVICE:-cuda}"
echo "Node $(hostname) | partition ${SLURM_JOB_PARTITION:-none} | job ${SLURM_JOB_ID:-none} | Exp 3 run: ${RUN:-auto} | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 || echo "nvidia-smi not available"
[ -x "$PY" ] || { echo "EXP 3 EVALUATION JOB STOPPED | Python environment not found: $PY"; exit 1; }
cd "$PROJECT" || { echo "EXP 3 EVALUATION JOB STOPPED | project folder not found: $PROJECT"; exit 1; }
if [ -n "$RUN" ]; then
  case "$RUN" in run_*) ;; *) echo "EXP 3 EVALUATION JOB STOPPED | the argument must be a run folder name (run_...): $RUN"; exit 1 ;; esac
  exec "$PY" v2/evaluate_exp3_v2.py --device "$DEVICE" --run "$RUN"
fi
exec "$PY" v2/evaluate_exp3_v2.py --device "$DEVICE"
