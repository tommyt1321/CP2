#!/bin/bash -l
#SBATCH --job-name=cp2-final-gen
#SBATCH --account=fet_student
#SBATCH --partition=gpu-8c-l4-1g,gpu-4c-l4-1g,gpu-2c-l4-1g
#SBATCH --gpus=1
#SBATCH --mem=0
#SBATCH --time=06:00:00
#SBATCH --output=/home/user/%u/CP2/environment/hpc_logs/%x_%j.out
#
# CP2 synthesis on SACF: a pool of images from one grade LoRA at one checkpoint for the Exp 2 training images
# (grade_check_generate.py, unchanged: instance prompt, 30 sampling steps, guidance 7.5, 512 x 512, copy check).
# Seeds start at 10000 by default, so the pool shares no seed with the grade checks (1000-1099) or the previews
# (0-7). final_filter.sbatch then grades and filters the pools and writes the manifests.
# Partitions: any 1-GPU L4 node (generation is GPU-bound).
#
# usage: sbatch ~/CP2/v2/synthesis/hpc/final_generate.sbatch <LoRA run folder name> <checkpoint> <images> [first seed]
#   e.g. sbatch --job-name=pool-g3 ~/CP2/v2/synthesis/hpc/final_generate.sbatch grade3_prior0.1_20261211_040256 1000 2900
set -uo pipefail
USAGE="usage: sbatch final_generate.sbatch <LoRA run folder name> <checkpoint> <images> [first seed, default 10000]"
RUN_NAME="${1:?$USAGE}"; STEP="${2:?$USAGE}"; IMAGES="${3:?$USAGE}"; FIRST="${4:-10000}"
for v in "$STEP" "$IMAGES" "$FIRST"; do case "$v" in ''|*[!0-9]*) echo "$USAGE"; exit 1 ;; esac; done
PROJECT="${CP2_ROOT:-$HOME/CP2}"
SD_ENV="${SD_ENV:-$HOME/envs/sd}"
DEVICE="${GRADE_CHECK_DEVICE:-cuda}"
SIZE="${GRADE_CHECK_SIZE:-512}"; SAMPLING="${GRADE_CHECK_SAMPLING_STEPS:-30}"
RUN="$PROJECT/environment/synthesis_v2/lora_runs/$RUN_NAME"
stop() { echo "FINAL GENERATION STOPPED | $*"; exit 1; }
echo "Node $(hostname) | partition ${SLURM_JOB_PARTITION:-none} | job ${SLURM_JOB_ID:-none} | $RUN_NAME | checkpoint $STEP | $IMAGES images from seed $FIRST | $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>&1 || echo "nvidia-smi not available"
[ -x "$SD_ENV/bin/python" ] || stop "Stable Diffusion environment not found: $SD_ENV"
[ -f "$RUN/run_settings.json" ] || stop "LoRA run not found: $RUN"
GRADE=$("$SD_ENV/bin/python" -c "import json, sys; print(json.load(open(sys.argv[1]))['grade'])" "$RUN/run_settings.json") || stop "cannot read the grade of $RUN"
OUT="$PROJECT/environment/synthesis_v2/final_pools/pool_g${GRADE}_s${STEP}_${SLURM_JOB_ID:-$(date -u +%Y%m%d_%H%M%S)}"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1   # everything is local; nothing is downloaded
mkdir -p "$OUT" || stop "cannot create $OUT"
echo "Pool folder: $OUT"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -l 10 >> "$OUT/gpu_usage.csv" 2>/dev/null &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT
T0=$(date +%s)
"$SD_ENV/bin/python" "$PROJECT/v2/synthesis/grade_check_generate.py" --out "$OUT" --runs "$RUN" --steps "$STEP" \
  --images "$IMAGES" --first-seed "$FIRST" --sampling-steps "$SAMPLING" --guidance 7.5 --size "$SIZE" --device "$DEVICE" \
  || stop "generation failed"
kill $SAMPLER 2>/dev/null
echo "Time: $(( ($(date +%s) - T0) / 60 )) min"
awk -F', ' 'NF>=3 {if ($3>m) m=$3; u+=$2; n++} END {if (n) printf "GPU: memory used max %d MiB | utilisation mean %.0f%% (%d samples)\n", m, u/n, n}' "$OUT/gpu_usage.csv"
echo "FINAL GENERATION DONE | $OUT | $(date)"
