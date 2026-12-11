#!/bin/bash -l
#SBATCH --job-name=cp2-img2img-check
#SBATCH --account=fet_student
#SBATCH --partition=gpu-8c-l4-1g,gpu-4c-l4-1g,gpu-2c-l4-1g
#SBATCH --gpus=1
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --output=/home/user/%u/CP2/environment/hpc_logs/%x_%j.out
#
# CP2 synthesis on SACF: img2img grade check for grade 1 (its text-to-image check failed in jobs 9394 and 9426).
#   1. v2/synthesis/img2img_generate.py (~/envs/sd): for each grade LoRA (prior-loss weight 0.1 runs, checkpoint 1000),
#      100 real training images of the grade, img2img at strengths 0.25, 0.5 and 0.75, seeds 2000-2099, 30 sampling
#      steps x strength, guidance 7.5, 512 x 512, with the copy check. Grades 2-4 are made the same way so that the
#      grade check has its control (other grades' images predicted as grade 1).
#   2. v2/synthesis/grade_check_classify.py (~/envs/cp2), unchanged: the Exp 1 classifiers grade every image; the
#      column "step" in its report is strength x 1000.
#   3. v2/synthesis/img2img_decide.py (~/envs/cp2): the strength rule for grade 1 and the pool size.
#
# usage: sbatch ~/CP2/v2/synthesis/hpc/img2img_check.sbatch [images per grade and strength, default 100]
#        sbatch ~/CP2/v2/synthesis/hpc/img2img_check.sbatch grade environment/synthesis_v2/img2img_check/check_<job>
#          (grading and decision only, for images that are already generated)
set -uo pipefail
USAGE="usage: sbatch img2img_check.sbatch [images per set] | sbatch img2img_check.sbatch grade <check folder>"
PROJECT="${CP2_ROOT:-$HOME/CP2}"
SD_ENV="${SD_ENV:-$HOME/envs/sd}"
CP2_PY="${CP2_PY:-$HOME/envs/cp2/bin/python}"
DEVICE="${GRADE_CHECK_DEVICE:-cuda}"
HERE="$PROJECT/v2/synthesis"
# the four LoRA runs of 11 Dec 2026 (prior-loss weight 0.1, grades 1-4) and the four Exp 1 runs (A0, A1, A2, A3)
LORA_RUNS="${IMG2IMG_LORA_RUNS:-grade1_prior0.1_20261211_033319 grade2_prior0.1_20261211_034013 grade3_prior0.1_20261211_040256 grade4_prior0.1_20261211_042313}"
CLASSIFIER_RUNS="${GRADE_CHECK_CLASSIFIER_RUNS:-run_20261209_174545_c44a43 run_20261209_174545_5d4ac2 run_20261209_174542_e91431 run_20261209_174545_aae753}"
CHECKPOINT="${IMG2IMG_CHECKPOINT:-1000}"
STRENGTHS="${IMG2IMG_STRENGTHS:-0.25 0.5 0.75}"
SEEDS_FROM=2000; GUIDANCE=7.5
SIZE="${GRADE_CHECK_SIZE:-512}"; SAMPLING="${GRADE_CHECK_SAMPLING_STEPS:-30}"
stop() { echo "IMG2IMG CHECK STOPPED | $*"; exit 1; }

if [ "${1:-}" = "grade" ]; then
  [ -n "${2:-}" ] || { echo "$USAGE"; exit 1; }
  OUT="$PROJECT/$2"; IMAGES="-"; GENERATE=0
else
  IMAGES="${1:-100}"; GENERATE=1
  case "$IMAGES" in ''|*[!0-9]*) echo "$USAGE"; exit 1 ;; esac
  [ $# -le 1 ] || { echo "$USAGE"; exit 1; }
  OUT="$PROJECT/environment/synthesis_v2/img2img_check/check_${SLURM_JOB_ID:-$(date -u +%Y%m%d_%H%M%S)}"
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
  "$SD_ENV/bin/python" "$HERE/img2img_generate.py" --out "$OUT" --runs "${LORA_PATHS[@]}" --checkpoint "$CHECKPOINT" \
    --strengths $STRENGTHS --images "$IMAGES" --first-seed "$SEEDS_FROM" --sampling-steps "$SAMPLING" \
    --guidance "$GUIDANCE" --size "$SIZE" --device "$DEVICE" || stop "generation failed"
fi
MID=$(date +%s)
echo "Grading: in the report below, the column 'step' is the img2img strength x 1000 (250 = 0.25)."
if [ ! -f "$OUT/grade_check_summary.json" ]; then
  "$CP2_PY" "$HERE/grade_check_classify.py" --check "$OUT" --classifier-runs "${CLASSIFIER_PATHS[@]}" --device "$DEVICE" \
    || stop "grading failed; the generated images stay in $OUT (grading only: sbatch ~/CP2/v2/synthesis/hpc/img2img_check.sbatch grade ${OUT#$PROJECT/})"
fi
"$CP2_PY" "$HERE/img2img_decide.py" --check "$OUT" --grade 1 --amounts 2a=236,2b=410 || stop "decision step failed"
END=$(date +%s)
kill $SAMPLER 2>/dev/null
echo "Time: generation $(( (MID - START) / 60 )) min | grading and decision $(( (END - MID) / 60 )) min | total $(( (END - START) / 60 )) min"
awk -F', ' 'NF>=3 {if ($3>m) m=$3; u+=$2; n++} END {if (n) printf "GPU: memory used max %d MiB | utilisation mean %.0f%% (%d samples)\n", m, u/n, n}' "$OUT/gpu_usage.csv"
echo "IMG2IMG CHECK DONE | $OUT | $(date)"
