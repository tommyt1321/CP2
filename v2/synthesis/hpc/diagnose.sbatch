#!/bin/bash -l
#SBATCH --job-name=cp2-diagnose
#SBATCH --account=fet_student
#SBATCH --partition=gpu-4c-l4-1g
#SBATCH --gpus=1
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=/home/user/%u/CP2/environment/hpc_logs/%x_%j.out
#
# CP2 synthesis on SACF: diagnosis after the grade check (job 9394), in two independent parts.
#   Part 1, autoencoder: every validation image is resampled to 512 and passed through the Stable Diffusion 1.5
#     autoencoder (vae_check.py, ~/envs/sd); both versions are graded by the Exp 1 classifiers (vae_check_grade.py,
#     ~/envs/cp2). A grade whose recall drops shows signs that no generated image can carry.
#   Part 2, guidance: all four grade LoRAs at checkpoint 1000, seeds 1000-1099, guidance GUIDANCE instead of 7.5
#     (grade_check_generate.py and grade_check_classify.py, unchanged), then compared seed by seed with job 9394
#     (guidance_compare.py).
#   Then two contact sheets (diagnose_sheet.py) for a visual check.
#
# usage: sbatch ~/CP2/v2/synthesis/hpc/diagnose.sbatch [guidance scale, default 15]
set -uo pipefail
GUIDANCE="${1:-15}"
case "$GUIDANCE" in ''|*[!0-9.]*) echo "usage: sbatch diagnose.sbatch [guidance scale]"; exit 1 ;; esac
PROJECT="${CP2_ROOT:-$HOME/CP2}"
SD_ENV="${SD_ENV:-$HOME/envs/sd}"
CP2_PY="${CP2_PY:-$HOME/envs/cp2/bin/python}"
DEVICE="${GRADE_CHECK_DEVICE:-cuda}"
HERE="$PROJECT/v2/synthesis"
LORA_RUNS="${GRADE_CHECK_LORA_RUNS:-grade1_20261210_065336 grade2_20261210_073223 grade3_20261210_080826 grade4_20261210_084427}"
CLASSIFIER_RUNS="${GRADE_CHECK_CLASSIFIER_RUNS:-run_20261209_174545_c44a43 run_20261209_174545_5d4ac2 run_20261209_174542_e91431 run_20261209_174545_aae753}"
REFERENCE="${GRADE_CHECK_REFERENCE:-environment/synthesis_v2/grade_check/check_9394}"
STEP="${GRADE_CHECK_STEP:-1000}"
IMAGES="${GRADE_CHECK_IMAGES:-100}"
# image size and sampling steps can be overridden for tests on small models
SIZE="${GRADE_CHECK_SIZE:-512}"; SAMPLING="${GRADE_CHECK_SAMPLING_STEPS:-30}"
VAE_SPLIT="${VAE_CHECK_SPLIT:-environment/data_audit/split_v1/validation_v1.csv}"
stop() { echo "DIAGNOSIS STOPPED | $*"; exit 1; }

OUT="$PROJECT/environment/synthesis_v2/diagnose/diag_${SLURM_JOB_ID:-$(date -u +%Y%m%d_%H%M%S)}"
echo "Node $(hostname) | partition ${SLURM_JOB_PARTITION:-none} | job ${SLURM_JOB_ID:-none} | guidance $GUIDANCE | $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>&1 || echo "nvidia-smi not available"
cd "$PROJECT" || stop "project folder not found: $PROJECT"
[ -x "$CP2_PY" ] || stop "classifier environment not found: $CP2_PY"
[ -x "$SD_ENV/bin/python" ] || stop "Stable Diffusion environment not found: $SD_ENV"
LORA_PATHS=(); for r in $LORA_RUNS; do LORA_PATHS+=("$PROJECT/environment/synthesis_v2/lora_runs/$r"); done
CLASSIFIER_PATHS=(); for r in $CLASSIFIER_RUNS; do CLASSIFIER_PATHS+=("$PROJECT/environment/data_audit/training_v2/$r"); done
for p in "${LORA_PATHS[@]}"; do [ -f "$p/run_settings.json" ] || stop "LoRA run missing: $p"; done
for p in "${CLASSIFIER_PATHS[@]}"; do [ -f "$p/training_summary_v2.json" ] || stop "classifier run not finished or missing: $p"; done
[ -f "$PROJECT/$REFERENCE/grade_check_summary.json" ] || stop "graded reference folder missing: $REFERENCE"
MODEL_DIR=$("$SD_ENV/bin/python" -c "import json,sys; print(json.load(open(sys.argv[1]))['model_dir'])" "${LORA_PATHS[0]}/run_settings.json") \
  || stop "cannot read the model folder from ${LORA_PATHS[0]}/run_settings.json"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1   # everything is local; nothing is downloaded

mkdir -p "$OUT" || stop "cannot create $OUT"
echo "Diagnosis folder: $OUT"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -l 10 >> "$OUT/gpu_usage.csv" 2>/dev/null &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT
T0=$(date +%s); FAILED=""

echo "== part 1: autoencoder"
if "$SD_ENV/bin/python" "$HERE/vae_check.py" --out "$OUT/vae" --model-dir "$MODEL_DIR" --root "$PROJECT" \
     --images-csv "$VAE_SPLIT" --size "$SIZE" --device "$DEVICE"; then
  "$CP2_PY" "$HERE/vae_check_grade.py" --folder "$OUT/vae" --classifier-runs "${CLASSIFIER_PATHS[@]}" --root "$PROJECT" \
    --device "$DEVICE" || FAILED="$FAILED autoencoder-grading"
else
  FAILED="$FAILED autoencoder"
fi
T1=$(date +%s)

echo "== part 2: guidance $GUIDANCE at checkpoint $STEP"
G_OUT="$OUT/guidance_$GUIDANCE"
if "$SD_ENV/bin/python" "$HERE/grade_check_generate.py" --out "$G_OUT" --runs "${LORA_PATHS[@]}" --steps "$STEP" \
     --images "$IMAGES" --first-seed 1000 --sampling-steps "$SAMPLING" --guidance "$GUIDANCE" --size "$SIZE" --device "$DEVICE"; then
  if "$CP2_PY" "$HERE/grade_check_classify.py" --check "$G_OUT" --classifier-runs "${CLASSIFIER_PATHS[@]}" --root "$PROJECT" \
       --device "$DEVICE"; then
    "$CP2_PY" "$HERE/guidance_compare.py" --new "$G_OUT" --reference "$PROJECT/$REFERENCE" --step "$STEP" \
      || FAILED="$FAILED guidance-comparison"
  else
    FAILED="$FAILED guidance-grading"
  fi
else
  FAILED="$FAILED guidance-generation"
fi
T2=$(date +%s)

echo "== contact sheets"
"$CP2_PY" "$HERE/diagnose_sheet.py" --vae "$OUT/vae" --new "$G_OUT" --reference "$PROJECT/$REFERENCE" --step "$STEP" --out "$OUT" \
  || FAILED="$FAILED sheets"
kill $SAMPLER 2>/dev/null
echo "Time: autoencoder $(( (T1 - T0) / 60 )) min | guidance $(( (T2 - T1) / 60 )) min | total $(( ($(date +%s) - T0) / 60 )) min"
awk -F', ' 'NF>=3 {if ($3>m) m=$3; u+=$2; n++} END {if (n) printf "GPU: memory used max %d MiB | utilisation mean %.0f%% (%d samples)\n", m, u/n, n}' "$OUT/gpu_usage.csv"
if [ -n "$FAILED" ]; then echo "DIAGNOSIS DONE WITH FAILURES:$FAILED | $OUT | $(date)"; exit 1; fi
echo "DIAGNOSIS DONE | $OUT | $(date)"
