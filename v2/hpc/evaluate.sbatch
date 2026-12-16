#!/bin/bash -l
#SBATCH --job-name=cp2-evaluate
#SBATCH --account=fet_student
#SBATCH --partition=gpu-4c-l4-1g
#SBATCH --gpus=1
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --output=/home/user/%u/CP2/environment/hpc_logs/%x_%j.out
#
# CP2 v2 on SACF: the five v2 classifiers (Exp 1 A0-A3, Exp 2a A3) on the APTOS test split and the IDRiD
# external cohorts (v2/evaluate_v2.py), on the GPU type of the training runs.
#
# Optional first argument: the IDRiD archive made on the laptop (see v2/README.md, step 6) and uploaded to the
# home folder. It may only hold the IDRiD grading images and the IDRiD cohort/preprocessing records; it is
# unpacked into ~/CP2 (files that already exist are kept), and evaluate_v2.py then checks every file against
# its recorded SHA-256 before any image is decoded.
#   sbatch ~/CP2/v2/hpc/evaluate.sbatch ~/idrid_eval_v1.tar     # first time
#   sbatch ~/CP2/v2/hpc/evaluate.sbatch                         # IDRiD files already in ~/CP2
# Result: ~/CP2/environment/data_audit/evaluation_v2/run_*/ and run_*_results.tar next to it (download the .tar).
set -uo pipefail
ARCHIVE="${1:-}"
PROJECT="${CP2_ROOT:-$HOME/CP2}"
PY="${CP2_PY:-$HOME/envs/cp2/bin/python}"
DEVICE="${CP2_DEVICE:-cuda}"
echo "Node $(hostname) | partition ${SLURM_JOB_PARTITION:-none} | job ${SLURM_JOB_ID:-none} | IDRiD archive: ${ARCHIVE:-none} | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 || echo "nvidia-smi not available"
[ -x "$PY" ] || { echo "EVALUATION JOB STOPPED | Python environment not found: $PY"; exit 1; }
cd "$PROJECT" || { echo "EVALUATION JOB STOPPED | project folder not found: $PROJECT"; exit 1; }
if [ -n "$ARCHIVE" ]; then
  [ -f "$ARCHIVE" ] || { echo "EVALUATION JOB STOPPED | archive not found: $ARCHIVE"; exit 1; }
  LIST=$(tar -tf "$ARCHIVE") || { echo "EVALUATION JOB STOPPED | cannot read the archive: $ARCHIVE"; exit 1; }
  ALLOWED='^(IDRiD/processed_384_v1/rgb/grading/|environment/data_audit/idrid_preprocessing_v1/aligned_384_v1/|environment/data_audit/idrid_final_cohort_v1/final_aptos_idrid_v1/)'
  OTHER=$(printf '%s\n' "$LIST" | grep -Ev "$ALLOWED" | head -3)
  [ -z "$OTHER" ] || { echo "EVALUATION JOB STOPPED | the archive holds files outside the IDRiD folders, e.g.: $OTHER"; exit 1; }
  echo "Unpacking $ARCHIVE ($(printf '%s\n' "$LIST" | grep -c '\.png$') PNG files) into $PROJECT; files that already exist are kept"
  tar -xf "$ARCHIVE" --skip-old-files || { echo "EVALUATION JOB STOPPED | unpacking failed"; exit 1; }
fi
exec "$PY" v2/evaluate_v2.py --device "$DEVICE"
