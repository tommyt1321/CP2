#!/bin/bash -l
#SBATCH --job-name=cp2-lora
#SBATCH --account=fet_student
#SBATCH --partition=gpu-4c-l4-1g
#SBATCH --gpus=1
#SBATCH --mem=0
#SBATCH --time=12:00:00
#SBATCH --output=/home/user/%u/CP2/environment/hpc_logs/%x_%j.out
#
# CP2 synthesis on SACF: one LoRA for one grade (diffusers DreamBooth LoRA script, SD 1.5), then preview images
# for step 0 and every checkpoint (v2/synthesis/preview_lora.py). Needs hpc/setup_sd.sbatch to have passed.
#
# usage: sbatch [--job-name=NAME] train_lora.sbatch [--prior-weight W] <grade 1-4> [max steps, default 6000] [checkpoint every, default 500] [run folder to continue]
#   check job first (grade 3, 200 steps):  sbatch --job-name=lora-check ~/CP2/v2/synthesis/hpc/train_lora.sbatch 3 200 100
#   full runs:                             sbatch --job-name=lora-g1 ~/CP2/v2/synthesis/hpc/train_lora.sbatch 1
#   continue a run that was cut:           sbatch --job-name=lora-g2 ~/CP2/v2/synthesis/hpc/train_lora.sbatch 2 6000 500 environment/synthesis_v2/lora_runs/<run>
#   another prior-loss weight (11 Dec):    sbatch --job-name=lora-g1-p0.1 ~/CP2/v2/synthesis/hpc/train_lora.sbatch --prior-weight 0.1 1 3000
#     (run folder grade<g>_prior<W>_<UTC time>; hpc/retrain_prior.sh submits all four grades and the grade check)
# The settings are listed in v2/synthesis/README.md; every value is one variable below.
set -uo pipefail
USAGE="usage: sbatch train_lora.sbatch [--prior-weight W] <grade 1-4> [max steps] [checkpoint every] [run folder to continue]"
# prior-loss weight: 1.0 (DreamBooth's lambda, the 10 Dec runs) unless given; the run folder name then carries it
PRIOR_WEIGHT=1.0; TAG=""
if [ "${1:-}" = "--prior-weight" ]; then
  [ $# -ge 2 ] || { echo "$USAGE"; exit 1; }
  PRIOR_WEIGHT="$2"; shift 2
  [[ "$PRIOR_WEIGHT" =~ ^[0-9]+([.][0-9]+)?$ ]] && awk -v w="$PRIOR_WEIGHT" 'BEGIN{exit !(w > 0)}' \
    || { echo "LORA JOB STOPPED | the prior-loss weight must be a number above 0: $PRIOR_WEIGHT"; exit 1; }
  TAG="_prior$PRIOR_WEIGHT"
fi
GRADE="${1:?$USAGE}"
STEPS="${2:-6000}"
EVERY="${3:-500}"
CONTINUE="${4:-}"
PROJECT="${CP2_ROOT:-$HOME/CP2}"
SD_ENV="${SD_ENV:-$HOME/envs/sd}"
MODEL="${SD_MODELS:-$HOME/models}/sd15_lora_base"
HERE="$PROJECT/v2/synthesis"
DATA="$PROJECT/environment/synthesis_v2"
MANIFEST="$DATA/images_512_manifest.csv"
# settings (README.md); resolution, precision and preview device can be overridden for tests on small models
RANK=8; LR=1e-4; SEED=42
RESOLUTION="${LORA_RESOLUTION:-512}"; PRECISION="${LORA_PRECISION:-fp16}"; PREVIEW_DEVICE="${PREVIEW_DEVICE:-cuda}"
case "$GRADE" in
  1) STAGE="mild DR" ;; 2) STAGE="moderate DR" ;; 3) STAGE="severe DR" ;; 4) STAGE="proliferative DR" ;;
  *) echo "$USAGE"; exit 1 ;;
esac
PROMPT="A color fundus image in $STAGE stage."
CLASS_PROMPT="A color fundus image."
stop() { echo "LORA JOB STOPPED | $*"; exit 1; }

echo "Node $(hostname) | partition ${SLURM_JOB_PARTITION:-none} | job ${SLURM_JOB_ID:-none} | grade $GRADE | $STEPS steps, checkpoint every $EVERY | prior-loss weight $PRIOR_WEIGHT | $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>&1 || echo "nvidia-smi not available"
[ -x "$SD_ENV/bin/python" ] || stop "environment not found: $SD_ENV (run hpc/setup_sd.sbatch first)"
[ -f "$MODEL/model_index.json" ] || stop "model folder not found: $MODEL (run hpc/setup_sd.sbatch first)"
[ -f "$MANIFEST" ] || stop "image manifest not found: $MANIFEST (run hpc/setup_sd.sbatch first)"
cd "$PROJECT" || stop "project folder not found: $PROJECT"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1   # everything is local; nothing is downloaded during training

# Instance and class folders hold links to the prepared images: the training script reads every file in a folder.
"$SD_ENV/bin/python" - "$MANIFEST" "$DATA/lora_data" "$GRADE" <<'EOF' || stop "could not build the instance/class folders"
import csv, os, sys
from pathlib import Path
manifest, base, grade = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
rows = list(csv.DictReader(open(manifest, encoding='utf-8', newline='')))
root = manifest.parent.parent.parent  # project root
for name, chosen in (('class_all', rows), (f'grade_{grade}', [r for r in rows if int(r['diagnosis']) == grade])):
    folder = base / name
    folder.mkdir(parents=True, exist_ok=True)
    wanted = {r['id_code'] + '.png': (root / r['output_path']).resolve() for r in chosen}
    for f in folder.iterdir():
        if f.name not in wanted:
            f.unlink()
    for fname, target in wanted.items():
        link = folder / fname
        if not (link.is_symlink() and link.resolve() == target):
            if link.exists() or link.is_symlink():
                link.unlink()
            os.symlink(target, link)
    assert sorted(p.name for p in folder.iterdir()) == sorted(wanted) and all(p.resolve().is_file() for p in folder.iterdir())
    print(f'{name}: {len(wanted)} images')
EOF
N_CLASS=$(ls "$DATA/lora_data/class_all" | wc -l)
N_INST=$(ls "$DATA/lora_data/grade_$GRADE" | wc -l)

if [ -n "$CONTINUE" ]; then
  RUN="$PROJECT/$CONTINUE"
  [ -f "$RUN/run_settings.json" ] || stop "no run_settings.json in $RUN"
  STORED=$("$SD_ENV/bin/python" -c "import json, sys; print(json.load(open(sys.argv[1]))['prior_loss_weight'])" "$RUN/run_settings.json") \
    || stop "cannot read the prior-loss weight of $RUN"
  awk -v a="$STORED" -v b="$PRIOR_WEIGHT" 'BEGIN{exit !(a + 0 == b + 0)}' \
    || stop "$RUN was trained with prior-loss weight $STORED; continue it with --prior-weight $STORED"
  RESUME=(--resume_from_checkpoint latest)
else
  RUN="$DATA/lora_runs/grade${GRADE}${TAG}_$(date -u +%Y%m%d_%H%M%S)"
  mkdir -p "$RUN"
  RESUME=()
fi
"$SD_ENV/bin/python" - "$RUN/run_settings.json" <<EOF
import json, sys
settings = {'grade': $GRADE, 'stage': "$STAGE", 'instance_prompt': "$PROMPT", 'class_prompt': "$CLASS_PROMPT",
            'instance_images': $N_INST, 'class_images': $N_CLASS, 'max_train_steps': $STEPS, 'checkpointing_steps': $EVERY,
            'rank': $RANK, 'learning_rate': $LR, 'lr_scheduler': 'constant', 'lr_warmup_steps': 0, 'train_batch_size': 1,
            'gradient_accumulation_steps': 1, 'prior_loss_weight': $PRIOR_WEIGHT, 'resolution': $RESOLUTION,
            'mixed_precision': "$PRECISION", 'seed': $SEED, 'center_crop': True,
            'model_dir': "$MODEL", 'manifest': "$MANIFEST", 'images_dir': "$DATA/images_512",
            'script': 'v2/synthesis/third_party/train_dreambooth_lora.py (diffusers v0.43.0, unchanged)',
            'slurm_job_id': "${SLURM_JOB_ID:-}", 'continued': bool("$CONTINUE")}
json.dump(settings, open(sys.argv[1], 'w'), indent=2)
EOF
echo "Run folder: $RUN | instance images $N_INST | class images $N_CLASS | prompt \"$PROMPT\""

# GPU use and memory every 10 s, for the cost and memory record
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -l 10 > "$RUN/gpu_usage.csv" 2>/dev/null &
SAMPLER=$!
START=$(date +%s)
"$SD_ENV/bin/python" "$HERE/third_party/train_dreambooth_lora.py" \
  --pretrained_model_name_or_path "$MODEL" \
  --instance_data_dir "$DATA/lora_data/grade_$GRADE" --instance_prompt "$PROMPT" \
  --class_data_dir "$DATA/lora_data/class_all" --class_prompt "$CLASS_PROMPT" \
  --with_prior_preservation --prior_loss_weight "$PRIOR_WEIGHT" --num_class_images "$N_CLASS" \
  --resolution "$RESOLUTION" --center_crop --train_batch_size 1 --gradient_accumulation_steps 1 \
  --learning_rate "$LR" --lr_scheduler constant --lr_warmup_steps 0 \
  --max_train_steps "$STEPS" --checkpointing_steps "$EVERY" --rank "$RANK" \
  --mixed_precision "$PRECISION" --seed "$SEED" --report_to tensorboard \
  --output_dir "$RUN" "${RESUME[@]}"
CODE=$?
END=$(date +%s)
kill $SAMPLER 2>/dev/null
[ $CODE -eq 0 ] || stop "training failed (exit $CODE); checkpoints so far stay in $RUN"
[ -f "$RUN/pytorch_lora_weights.safetensors" ] || stop "final LoRA weights missing"
SECS=$((END - START))
echo "Training: $SECS s for up to $STEPS steps ($(awk -v s=$SECS -v n=$STEPS 'BEGIN{printf "%.3f", s/n}') s per step incl. loading)"
awk -F', ' 'NF>=3 {if ($3>m) m=$3; u+=$2; n++} END {if (n) printf "GPU: memory used max %d MiB | utilisation mean %.0f%% (%d samples)\n", m, u/n, n}' "$RUN/gpu_usage.csv"
ls -d "$RUN"/checkpoint-* 2>/dev/null | wc -l | xargs echo "checkpoints:"

"$SD_ENV/bin/python" "$HERE/preview_lora.py" --run "$RUN" --device "$PREVIEW_DEVICE" || stop "previews failed (the LoRA weights are saved)"
echo "LORA JOB DONE | grade $GRADE | $RUN | $(date)"
echo "Look at: $RUN/previews/overview.jpg and grid_step_*.jpg; numbers in previews/preview_summary.json"
