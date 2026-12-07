#!/bin/bash -l
#SBATCH --job-name=cp2-setup-data
#SBATCH --account=fet_student
#SBATCH --partition=cpu-8c-cmp
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH --output=/home/user/%u/CP2/environment/hpc_logs/%x_%j.out
#
# CP2 v2 on SACF: unpack the data archive uploaded through File Manager into ~/CP2 and check
# every processed image against its SHA-256 in the preprocessing manifest. Runs on a CPU node
# because SACF asks not to unpack many files on the login node.
#
# Submit from the login node (Clusters -> Lumiere Shell Access):
#   sbatch ~/CP2/v2/hpc/setup_data.sbatch                          # archive at ~/cp2_data_v1.tar
#   sbatch ~/CP2/v2/hpc/setup_data.sbatch /path/to/cp2_data_v1.tar
# The log is written to ~/CP2/environment/hpc_logs/ (create that folder before submitting).
set -euo pipefail
PROJECT="${CP2_ROOT:-$HOME/CP2}"
ARCHIVE="${1:-$HOME/cp2_data_v1.tar}"
MANIFEST=environment/data_audit/preprocessing_v1/preprocessing_manifest_v1.csv
echo "Node $(hostname) | partition ${SLURM_JOB_PARTITION:-none} | job ${SLURM_JOB_ID:-none} | $(date)"
[ -f "$ARCHIVE" ] || { echo "SETUP STOPPED | archive not found: $ARCHIVE"; exit 1; }
cd "$PROJECT"
echo "Unpacking $ARCHIVE ($(du -h "$ARCHIVE" | cut -f1)) into $PROJECT"
tar -xf "$ARCHIVE"
for f in environment/data_audit/split_v1/train_v1.csv environment/data_audit/split_v1/validation_v1.csv \
         environment/data_audit/split_v1/test_v1.csv \
         environment/data_audit/preprocessing_v1/preprocessing_summary_v1.json "$MANIFEST"; do
  [ -f "$f" ] || { echo "SETUP STOPPED | missing $f"; exit 1; }
done
ls -d environment/data_audit/classifier_v1/run_* >/dev/null 2>&1 || { echo "SETUP STOPPED | no classifier_v1 run folder"; exit 1; }
echo "PNG files in processed_images_384_v1: $(find processed_images_384_v1 -maxdepth 1 -name '*.png' | wc -l)"
expected=$(tail -n +2 "$MANIFEST" | wc -l)
if tail -n +2 "$MANIFEST" | awk -F, '{print $19" *"$6}' | sha256sum -c --quiet; then
  echo "SETUP PASS | all $expected images match the manifest SHA-256 | $(date)"
else
  echo "SETUP STOPPED | the files listed above are missing or differ from the manifest"; exit 1
fi
