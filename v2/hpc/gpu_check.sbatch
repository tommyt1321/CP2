#!/bin/bash -l
#SBATCH --job-name=cp2-gpu-check
#SBATCH --account=fet_student
#SBATCH --partition=gpu-4c-l4-1g
#SBATCH --gpus=1
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=/home/user/%u/CP2/environment/hpc_logs/%x_%j.out
#
# CP2 v2 on SACF, first check on a GPU node: node and GPU, internet from the compute node,
# the v2 smoke for both schedulers (formal training on this platform needs a smoke PASS with
# the same code, data, versions and device type), then v2/time_v2.py (epoch-time estimate).
# No formal training run is started. Expected run time 15-30 min; the 1-hour limit caps the cost.
#
# Submit from the login node (Clusters -> Lumiere Shell Access):
#   sbatch ~/CP2/v2/hpc/gpu_check.sbatch                              # gpu-4c-l4-1g
#   sbatch --partition=gpu-2c-l4-1g ~/CP2/v2/hpc/gpu_check.sbatch     # same check on the 2-core L4
# The log is written to ~/CP2/environment/hpc_logs/.
set -uo pipefail
PROJECT="${CP2_ROOT:-$HOME/CP2}"
PY="${CP2_PY:-$HOME/envs/cp2/bin/python}"
DEVICE="${CP2_DEVICE:-cuda}"
echo "== node"
echo "Node $(hostname) | partition ${SLURM_JOB_PARTITION:-none} | job ${SLURM_JOB_ID:-none} | CPUs $(nproc) | $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv 2>&1 || echo "nvidia-smi not available"
echo "== internet from this compute node"
for u in https://pypi.org https://huggingface.co https://download.pytorch.org; do
  c=$(curl -sI -o /dev/null -m 10 -w '%{http_code}' "$u")
  printf "%-28s %s\n" "$u" "$([ "$c" = 000 ] && echo blocked || echo "ok ($c)")"
done
[ -x "$PY" ] || { echo "GPU CHECK STOPPED | Python environment not found: $PY"; exit 1; }
cd "$PROJECT"
"$PY" -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
echo "== v2 smoke: plateau"
"$PY" v2/train_v2.py --scheduler plateau --device "$DEVICE" || { echo "GPU CHECK STOPPED | smoke (plateau) failed"; exit 1; }
echo "== v2 smoke: cosine"
"$PY" v2/train_v2.py --scheduler cosine --device "$DEVICE" || { echo "GPU CHECK STOPPED | smoke (cosine) failed"; exit 1; }
echo "== timing (A3)"
"$PY" v2/time_v2.py --device "$DEVICE" ${TIMING_ARGS:-} || { echo "GPU CHECK STOPPED | timing failed"; exit 1; }
echo "GPU CHECK DONE | $(date)"
