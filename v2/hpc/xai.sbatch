#!/bin/bash -l
#SBATCH --job-name=cp2-xai
#SBATCH --account=fet_student
#SBATCH --partition=gpu-4c-l4-1g
#SBATCH --gpus=1
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --output=/home/user/%u/CP2/environment/hpc_logs/%x_%j.out
#
# CP2 v2 on SACF: the v1 explanation pipeline (stages 1-5 of v2/xai_v2.py) for one v2 A3 model, on the GPU type
# of the training runs. Stage 5 reads the IDRiD segmentation files that xai_boundary.sbatch unpacks, so submit that
# job first and let this one wait for it (see v2/README.md, step 7):
#   sbatch --dependency=afterany:<boundary job> --partition=gpu-4c-l4-1g,gpu-8c-l4-1g ~/CP2/v2/hpc/xai.sbatch Exp1_A3
#   sbatch --dependency=afterany:<boundary job> --partition=gpu-4c-l4-1g,gpu-8c-l4-1g ~/CP2/v2/hpc/xai.sbatch Exp2a_A3
# The same command continues a stopped run: committed images and interventions are kept.
# Result: ~/CP2/environment/data_audit/xai_v2/<model>_results.tar (download it); per-image evidence stays on SACF.
set -uo pipefail
MODEL="${1:-}"
PROJECT="${CP2_ROOT:-$HOME/CP2}"
PY="${CP2_PY:-$HOME/envs/cp2/bin/python}"
DEVICE="${CP2_DEVICE:-cuda}"
echo "Node $(hostname) | partition ${SLURM_JOB_PARTITION:-none} | job ${SLURM_JOB_ID:-none} | model: ${MODEL:-none} | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 || echo "nvidia-smi not available"
echo "Free space in the home folder: $(df -h "$HOME" | awk 'NR==2 {print $4}')"
case "$MODEL" in
  Exp1_A3|Exp2a_A3) ;;
  *) echo "XAI JOB STOPPED | first argument must be Exp1_A3 or Exp2a_A3"; exit 1 ;;
esac
[ -x "$PY" ] || { echo "XAI JOB STOPPED | Python environment not found: $PY"; exit 1; }
cd "$PROJECT" || { echo "XAI JOB STOPPED | project folder not found: $PROJECT"; exit 1; }
exec "$PY" v2/xai_v2.py "$MODEL" --device "$DEVICE"
