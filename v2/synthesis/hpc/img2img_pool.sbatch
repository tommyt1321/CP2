#!/bin/bash -l
#SBATCH --job-name=cp2-img2img-pool
#SBATCH --account=fet_student
#SBATCH --partition=gpu-8c-l4-1g,gpu-4c-l4-1g,gpu-2c-l4-1g
#SBATCH --gpus=1
#SBATCH --mem=0
#SBATCH --time=06:00:00
#SBATCH --output=/home/user/%u/CP2/environment/hpc_logs/%x_%j.out
#
# CP2 synthesis on SACF: a pool of img2img images from one grade LoRA at one checkpoint and one strength, for the
# Exp 2 training images (img2img_generate.py --pool: the grade's real training images in a fixed random order, reused
# in turn; 30 sampling steps x strength, guidance 7.5, 512 x 512, copy check). Seeds start at 10000 by default. The
# pool folder has the same form as a final_generate.sbatch pool, so final_filter.sbatch takes it with the others.
# Partitions: any 1-GPU L4 node (generation is GPU-bound).
#
# usage: sbatch ~/CP2/v2/synthesis/hpc/img2img_pool.sbatch <LoRA run folder name> <checkpoint> <strength> <images> [first seed]
#   e.g. sbatch --job-name=pool-g1 ~/CP2/v2/synthesis/hpc/img2img_pool.sbatch grade1_prior0.1_20261211_033319 1000 0.5 1200
set -uo pipefail
USAGE="usage: sbatch img2img_pool.sbatch <LoRA run folder name> <checkpoint> <strength> <images> [first seed, default 10000]"
RUN_NAME="${1:?$USAGE}"; STEP="${2:?$USAGE}"; STRENGTH="${3:?$USAGE}"; IMAGES="${4:?$USAGE}"; FIRST="${5:-10000}"
for v in "$STEP" "$IMAGES" "$FIRST"; do case "$v" in ''|*[!0-9]*) echo "$USAGE"; exit 1 ;; esac; done
[[ "$STRENGTH" =~ ^0?[.][0-9]+$ ]] || { echo "$USAGE (strength between 0 and 1, e.g. 0.5)"; exit 1; }
PROJECT="${CP2_ROOT:-$HOME/CP2}"
SD_ENV="${SD_ENV:-$HOME/envs/sd}"
DEVICE="${GRADE_CHECK_DEVICE:-cuda}"
SIZE="${GRADE_CHECK_SIZE:-512}"; SAMPLING="${GRADE_CHECK_SAMPLING_STEPS:-30}"
RUN="$PROJECT/environment/synthesis_v2/lora_runs/$RUN_NAME"
stop() { echo "IMG2IMG POOL STOPPED | $*"; exit 1; }
echo "Node $(hostname) | partition ${SLURM_JOB_PARTITION:-none} | job ${SLURM_JOB_ID:-none} | $RUN_NAME | checkpoint $STEP | strength $STRENGTH | $IMAGES images from seed $FIRST | $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>&1 || echo "nvidia-smi not available"
[ -x "$SD_ENV/bin/python" ] || stop "Stable Diffusion environment not found: $SD_ENV"
[ -f "$RUN/run_settings.json" ] || stop "LoRA run not found: $RUN"
GRADE=$("$SD_ENV/bin/python" -c "import json, sys; print(json.load(open(sys.argv[1]))['grade'])" "$RUN/run_settings.json") || stop "cannot read the grade of $RUN"
OUT="$PROJECT/environment/synthesis_v2/final_pools/pool_g${GRADE}_s${STEP}_img2img_${SLURM_JOB_ID:-$(date -u +%Y%m%d_%H%M%S)}"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1   # everything is local; nothing is downloaded
mkdir -p "$OUT" || stop "cannot create $OUT"
echo "Pool folder: $OUT"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -l 10 >> "$OUT/gpu_usage.csv" 2>/dev/null &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT
T0=$(date +%s)
"$SD_ENV/bin/python" "$PROJECT/v2/synthesis/img2img_generate.py" --pool --out "$OUT" --runs "$RUN" --checkpoint "$STEP" \
  --strengths "$STRENGTH" --images "$IMAGES" --first-seed "$FIRST" --sampling-steps "$SAMPLING" --guidance 7.5 \
  --size "$SIZE" --device "$DEVICE" || stop "generation failed"
kill $SAMPLER 2>/dev/null
echo "Time: $(( ($(date +%s) - T0) / 60 )) min"
awk -F', ' 'NF>=3 {if ($3>m) m=$3; u+=$2; n++} END {if (n) printf "GPU: memory used max %d MiB | utilisation mean %.0f%% (%d samples)\n", m, u/n, n}' "$OUT/gpu_usage.csv"
echo "IMG2IMG POOL DONE | $OUT | $(date)"
