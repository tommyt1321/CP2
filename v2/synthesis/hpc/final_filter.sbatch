#!/bin/bash -l
#SBATCH --job-name=cp2-final-filter
#SBATCH --account=fet_student
#SBATCH --partition=gpu-8c-l4-1g,gpu-4c-l4-1g
#SBATCH --gpus=1
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=/home/user/%u/CP2/environment/hpc_logs/%x_%j.out
#
# CP2 synthesis on SACF: grade and filter the generated pools and write the Exp 2 manifests (final_filter.py).
# Partitions: 8 or 4 CPU cores (the grading is CPU-bound; 2 cores would be several times slower).
#
# usage: sbatch ~/CP2/v2/synthesis/hpc/final_filter.sbatch [--mask-background] [--exclude <csv>] "<manifest>[;<manifest>...]" <pool folder> [...]
#   --exclude: images removed after the visual review (final_filter.py docstring; added 12 Dec 2026); path relative to ~/CP2
#   --mask-background: background outside the inscribed circle set to 0, copy recomputed, rim check (final_filter.py
#   docstring; added 11 Dec 2026 after the first run stopped on the border check)
#   manifest = name:grade=count,grade=count, e.g. "2a:3=124,4=190;2b:3=522,4=456"
#   pool folder relative to ~/CP2, e.g. environment/synthesis_v2/final_pools/pool_g3_s1000_<job>
set -uo pipefail
USAGE='usage: sbatch final_filter.sbatch [--mask-background] [--exclude <csv>] "<name:grade=count,...>[;...]" <pool folder> [<pool folder> ...]'
MASK=()
while [ $# -gt 0 ]; do
  case "$1" in
    --mask-background) MASK+=(--mask-background); shift ;;
    --exclude) [ -n "${2:-}" ] || { echo "$USAGE"; exit 1; }; MASK+=(--exclude "$2"); shift 2 ;;
    *) break ;;
  esac
done
SPECS="${1:?$USAGE}"; shift
[ $# -ge 1 ] || { echo "$USAGE"; exit 1; }
PROJECT="${CP2_ROOT:-$HOME/CP2}"
CP2_PY="${CP2_PY:-$HOME/envs/cp2/bin/python}"
DEVICE="${GRADE_CHECK_DEVICE:-cuda}"
CLASSIFIER_RUNS="${GRADE_CHECK_CLASSIFIER_RUNS:-run_20261209_174545_c44a43 run_20261209_174545_5d4ac2 run_20261209_174542_e91431 run_20261209_174545_aae753}"
stop() { echo "FINAL FILTER STOPPED | $*"; exit 1; }
OUT="environment/synthesis_v2/final/final_${SLURM_JOB_ID:-$(date -u +%Y%m%d_%H%M%S)}"
echo "Node $(hostname) | partition ${SLURM_JOB_PARTITION:-none} | job ${SLURM_JOB_ID:-none} | manifests $SPECS | ${MASK[*]:-no mask} | $(date)"
cd "$PROJECT" || stop "project folder not found: $PROJECT"
[ -x "$CP2_PY" ] || stop "classifier environment not found: $CP2_PY"
MANIFEST_ARGS=(); IFS=';' read -ra PARTS <<< "$SPECS"; for m in "${PARTS[@]}"; do MANIFEST_ARGS+=(--manifest "$m"); done
CLASSIFIER_PATHS=(); for r in $CLASSIFIER_RUNS; do CLASSIFIER_PATHS+=("$PROJECT/environment/data_audit/training_v2/$r"); done
for p in "$@"; do [ -f "$p/generate_summary.json" ] || stop "pool not found or not finished: $p"; done
T0=$(date +%s)
"$CP2_PY" "$PROJECT/v2/synthesis/final_filter.py" --pools "$@" --classifier-runs "${CLASSIFIER_PATHS[@]}" \
  "${MANIFEST_ARGS[@]}" "${MASK[@]}" --out "$OUT" --root "$PROJECT" --device "$DEVICE" || stop "filtering failed"
echo "Time: $(( ($(date +%s) - T0) / 60 )) min"
echo "FINAL FILTER DONE | $PROJECT/$OUT | $(date)"
