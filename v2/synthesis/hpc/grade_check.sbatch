#!/bin/bash -l
#SBATCH --job-name=cp2-gradecheck
#SBATCH --account=fet_student
#SBATCH --partition=gpu-4c-l4-1g
#SBATCH --gpus=1
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --output=/home/user/%u/CP2/environment/hpc_logs/%x_%j.out
#
# CP2 synthesis on SACF: grade check of the four grade LoRAs before Exp 2.
#   1. v2/synthesis/grade_check_generate.py (~/envs/sd): images per grade LoRA at checkpoints 1000, 1500 and 2000,
#      seeds 1000-1099, 30 sampling steps, guidance 7.5, 512 x 512, with the copy check.
#   2. v2/synthesis/grade_check_classify.py (~/envs/cp2): the four Exp 1 classifiers (A0-A3) grade every image,
#      after checking that they reproduce their saved validation logits.
#
# usage: sbatch ~/CP2/v2/synthesis/hpc/grade_check.sbatch [images per grade and checkpoint, default 100]
#        sbatch ~/CP2/v2/synthesis/hpc/grade_check.sbatch grade environment/synthesis_v2/grade_check/check_<job>
#          (grading only, for images that are already generated)
set -uo pipefail
USAGE="usage: sbatch grade_check.sbatch [images per set] | sbatch grade_check.sbatch grade <check folder>"
PROJECT="${CP2_ROOT:-$HOME/CP2}"
SD_ENV="${SD_ENV:-$HOME/envs/sd}"
CP2_PY="${CP2_PY:-$HOME/envs/cp2/bin/python}"
DEVICE="${GRADE_CHECK_DEVICE:-cuda}"
HERE="$PROJECT/v2/synthesis"
# the four LoRA runs of 10 Dec 2026 (grades 1-4) and the four Exp 1 runs (A0, A1, A2, A3)
LORA_RUNS="${GRADE_CHECK_LORA_RUNS:-grade1_20261210_065336 grade2_20261210_073223 grade3_20261210_080826 grade4_20261210_084427}"
CLASSIFIER_RUNS="${GRADE_CHECK_CLASSIFIER_RUNS:-run_20261209_174545_c44a43 run_20261209_174545_5d4ac2 run_20261209_174542_e91431 run_20261209_174545_aae753}"
STEPS="${GRADE_CHECK_STEPS:-1000 1500 2000}"
SEEDS_FROM=1000; GUIDANCE=7.5
# image size and sampling steps can be overridden for tests on small models
SIZE="${GRADE_CHECK_SIZE:-512}"; SAMPLING="${GRADE_CHECK_SAMPLING_STEPS:-30}"
stop() { echo "GRADE CHECK STOPPED | $*"; exit 1; }

if [ "${1:-}" = "grade" ]; then
  [ -n "${2:-}" ] || { echo "$USAGE"; exit 1; }
  OUT="$PROJECT/$2"; IMAGES="-"; GENERATE=0
else
  IMAGES="${1:-100}"; GENERATE=1
  case "$IMAGES" in ''|*[!0-9]*) echo "$USAGE"; exit 1 ;; esac
  OUT="$PROJECT/environment/synthesis_v2/grade_check/check_${SLURM_JOB_ID:-$(date -u +%Y%m%d_%H%M%S)}"
fi
echo "Node $(hostname) | partition ${SLURM_JOB_PARTITION:-none} | job ${SLURM_JOB_ID:-none} | images per set $IMAGES | $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>&1 || echo "nvidia-smi not available"
cd "$PROJECT" || stop "project folder not found: $PROJECT"
[ -x "$CP2_PY" ] || stop "classifier environment not found: $CP2_PY"
LORA_PATHS=(); for r in $LORA_RUNS; do LORA_PATHS+=("$PROJECT/environment/synthesis_v2/lora_runs/$r"); done
CLASSIFIER_PATHS=(); for r in $CLASSIFIER_RUNS; do CLASSIFIER_PATHS+=("$PROJECT/environment/data_audit/training_v2/$r"); done
for p in "${CLASSIFIER_PATHS[@]}"; do [ -f "$p/training_summary_v2.json" ] || stop "classifier run not finished or missing: $p"; done
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1   # everything is local; nothing is downloaded

mkdir -p "$OUT" || stop "cannot create $OUT"
echo "Check folder: $OUT"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -l 10 >> "$OUT/gpu_usage.csv" 2>/dev/null &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT
START=$(date +%s)
if [ "$GENERATE" = 1 ]; then
  [ -x "$SD_ENV/bin/python" ] || stop "Stable Diffusion environment not found: $SD_ENV"
  for p in "${LORA_PATHS[@]}"; do [ -f "$p/run_settings.json" ] || stop "LoRA run missing: $p"; done
  # shellcheck disable=SC2086
  "$SD_ENV/bin/python" "$HERE/grade_check_generate.py" --out "$OUT" --runs "${LORA_PATHS[@]}" --steps $STEPS \
    --images "$IMAGES" --first-seed "$SEEDS_FROM" --sampling-steps "$SAMPLING" --guidance "$GUIDANCE" --size "$SIZE" \
    --device "$DEVICE" || stop "generation failed"
fi
MID=$(date +%s)
"$CP2_PY" "$HERE/grade_check_classify.py" --check "$OUT" --classifier-runs "${CLASSIFIER_PATHS[@]}" --device "$DEVICE" \
  || stop "grading failed; the generated images stay in $OUT (grading only: sbatch ~/CP2/v2/synthesis/hpc/grade_check.sbatch grade ${OUT#$PROJECT/})"
END=$(date +%s)
kill $SAMPLER 2>/dev/null
echo "Time: generation $(( (MID - START) / 60 )) min | grading $(( (END - MID) / 60 )) min | total $(( (END - START) / 60 )) min"
awk -F', ' 'NF>=3 {if ($3>m) m=$3; u+=$2; n++} END {if (n) printf "GPU: memory used max %d MiB | utilisation mean %.0f%% (%d samples)\n", m, u/n, n}' "$OUT/gpu_usage.csv"
echo "GRADE CHECK DONE | $OUT | $(date)"
