#!/bin/bash -l
#SBATCH --job-name=cp2-xai-boundary
#SBATCH --account=fet_student
#SBATCH --partition=cpu-8c-cmp
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=/home/user/%u/CP2/environment/hpc_logs/%x_%j.out
#
# CP2 v2 on SACF: stage 6 of v2/xai_v2.py (superpixel boundary quality on the 81 IDRiD segmentation images, SLIC with
# boundary weight 0 vs 50; no model, CPU), after unpacking the IDRiD segmentation archive made on the laptop
# (v2/README.md, step 7). Unpacking happens here, on a compute node, because SACF asks not to unpack many files on
# the login node.
#   sbatch ~/CP2/v2/hpc/xai_boundary.sbatch ~/idrid_seg_v1.tar.gz     # first time
#   sbatch ~/CP2/v2/hpc/xai_boundary.sbatch                           # files already in ~/CP2
# The archive may only hold the IDRiD segmentation images and masks and three IDRiD records; it is unpacked into
# ~/CP2 (files that already exist are kept), and xai_v2.py checks every file against its recorded SHA-256.
# Result: ~/CP2/environment/data_audit/xai_v2/boundary_quality_K256_w50_results.tar (download it).
set -uo pipefail
ARCHIVE="${1:-}"
PROJECT="${CP2_ROOT:-$HOME/CP2}"
PY="${CP2_PY:-$HOME/envs/cp2/bin/python}"
echo "Node $(hostname) | partition ${SLURM_JOB_PARTITION:-none} | job ${SLURM_JOB_ID:-none} | IDRiD archive: ${ARCHIVE:-none} | $(date)"
[ -x "$PY" ] || { echo "BOUNDARY JOB STOPPED | Python environment not found: $PY"; exit 1; }
cd "$PROJECT" || { echo "BOUNDARY JOB STOPPED | project folder not found: $PROJECT"; exit 1; }
if [ -n "$ARCHIVE" ]; then
  [ -f "$ARCHIVE" ] || { echo "BOUNDARY JOB STOPPED | archive not found: $ARCHIVE"; exit 1; }
  LIST=$(tar -tf "$ARCHIVE") || { echo "BOUNDARY JOB STOPPED | cannot read the archive: $ARCHIVE"; exit 1; }
  ALLOWED='^(IDRiD/processed_384_v1/rgb/segmentation/|IDRiD/processed_384_v1/masks/segmentation/|IDRiD/raw/A\. Segmentation/2\. All Segmentation Groundtruths/|environment/data_audit/idrid_preprocessing_v1/aligned_384_v1/idrid_(segmentation|mask_manifest)_384_v1\.csv$|environment/data_audit/idrid_final_cohort_v1/final_aptos_idrid_v1/idrid_segmentation_primary_v1\.csv$)'
  OTHER=$(printf '%s\n' "$LIST" | grep -Ev "$ALLOWED" | head -3)
  [ -z "$OTHER" ] || { echo "BOUNDARY JOB STOPPED | the archive holds files outside the IDRiD segmentation folders, e.g.: $OTHER"; exit 1; }
  echo "Unpacking $ARCHIVE ($(printf '%s\n' "$LIST" | grep -c '\.png$') PNG, $(printf '%s\n' "$LIST" | grep -c '\.tif$') TIF files) into $PROJECT; files that already exist are kept"
  tar -xf "$ARCHIVE" --skip-old-files || { echo "BOUNDARY JOB STOPPED | unpacking failed"; exit 1; }
fi
exec "$PY" v2/xai_v2.py boundary
