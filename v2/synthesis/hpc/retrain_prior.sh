#!/bin/bash
# CP2 synthesis on SACF, run on the login node (it only submits jobs; nothing is computed here):
# the four grade LoRAs again with another prior-loss weight, then the grade check, which starts only after all four
# LoRA jobs have ended successfully (Slurm dependency afterok) and is compared image by image with job 9394.
#
# usage: bash ~/CP2/v2/synthesis/hpc/retrain_prior.sh [prior-loss weight, default 0.1] [max steps, default 3000]
#   If a LoRA job fails, the grade check stays pending ("DependencyNeverSatisfied"): cancel it with scancel.
set -uo pipefail
WEIGHT="${1:-0.1}"
STEPS="${2:-3000}"
PROJECT="${CP2_ROOT:-$HOME/CP2}"
HPC="$PROJECT/v2/synthesis/hpc"
REFERENCE="${GRADE_CHECK_REFERENCE:-environment/synthesis_v2/grade_check/check_9394}"
SBATCH="${SBATCH_CMD:-sbatch}"
[[ "$WEIGHT" =~ ^[0-9]+([.][0-9]+)?$ ]] && awk -v w="$WEIGHT" 'BEGIN{exit !(w > 0)}' || { echo "the prior-loss weight must be a number above 0: $WEIGHT"; exit 1; }
[[ "$STEPS" =~ ^[0-9]+$ ]] && [ "$STEPS" -ge 2000 ] || { echo "max steps must be a whole number of at least 2000 (the grade check uses checkpoints up to 2000): $STEPS"; exit 1; }
[ -f "$PROJECT/$REFERENCE/grade_check_summary.json" ] || { echo "reference grade check not found: $REFERENCE"; exit 1; }
JOBS=()
for GRADE in 1 2 3 4; do
  OUT=$("$SBATCH" --parsable --job-name="lora-g$GRADE-p$WEIGHT" "$HPC/train_lora.sbatch" --prior-weight "$WEIGHT" "$GRADE" "$STEPS") \
    || { echo "submission failed for grade $GRADE; jobs already submitted: ${JOBS[*]:-none}"; exit 1; }
  JOBS+=("${OUT%%;*}")
  echo "grade $GRADE LoRA (prior-loss weight $WEIGHT, $STEPS steps): job ${OUT%%;*}"
done
AFTER=$(IFS=:; echo "${JOBS[*]}")
OUT=$("$SBATCH" --parsable --dependency="afterok:$AFTER" --job-name="gradecheck-p$WEIGHT" "$HPC/grade_check.sbatch" 100 \
      --lora-prior "$WEIGHT" --compare-with "$REFERENCE") \
  || { echo "submission of the grade check failed; LoRA jobs: ${JOBS[*]}"; exit 1; }
echo "grade check: job ${OUT%%;*} (waits for jobs $AFTER; compared with $REFERENCE)"
echo "progress: squeue -u \$USER ; logs in $PROJECT/environment/hpc_logs/"
