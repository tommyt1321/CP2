#!/bin/bash -l
#SBATCH --job-name=cp2-setup-sd
#SBATCH --account=fet_student
#SBATCH --partition=cpu-8c-cmp
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=/home/user/%u/CP2/environment/hpc_logs/%x_%j.out
#
# CP2 synthesis on SACF, once: the Stable Diffusion environment (~/envs/sd), the SD 1.5 weights (~/models) and
# the 512 x 512 training images uploaded from the laptop. Downloads run here on a compute node, not on the login
# node. ~/envs/cp2 is only read: ~/envs/sd is a virtual environment on top of it that reuses its PyTorch.
#
# Submit from the login node (Clusters -> Lumiere Shell Access):
#   sbatch ~/CP2/v2/synthesis/hpc/setup_sd.sbatch                          # images archive at ~/cp2_synthesis_512.tar
#   sbatch ~/CP2/v2/synthesis/hpc/setup_sd.sbatch /path/to/archive.tar
# If the log says the internet is blocked on this CPU node, run the same job on a GPU node:
#   sbatch --partition=gpu-2c-l4-1g --gpus=1 ~/CP2/v2/synthesis/hpc/setup_sd.sbatch
# Running it again is safe: installed packages, complete weights and unpacked images are checked, not redone.
set -euo pipefail
PROJECT="${CP2_ROOT:-$HOME/CP2}"
CP2_ENV="${CP2_ENV:-$HOME/envs/cp2}"
SD_ENV="${SD_ENV:-$HOME/envs/sd}"
MODELS="${SD_MODELS:-$HOME/models}"
ARCHIVE="${1:-$HOME/cp2_synthesis_512.tar}"
HERE="$PROJECT/v2/synthesis"
DATA="$PROJECT/environment/synthesis_v2"
SCRIPT_SHA=f0197bdb9b05d47253ba4d2d2aaec228c86297605228c9df4cf7387aabe525b2   # diffusers v0.43.0 train_dreambooth_lora.py
stop() { echo "SETUP SD STOPPED | $*"; exit 1; }

echo "Node $(hostname) | partition ${SLURM_JOB_PARTITION:-none} | job ${SLURM_JOB_ID:-none} | CPUs $(nproc) | $(date)"
echo "== storage (25 GB personal quota)"
df -h "$HOME" | tail -1
du -sh "$HOME/envs" "$HOME/models" "$PROJECT" 2>/dev/null || true

echo "== internet from this node"
for u in https://pypi.org https://huggingface.co; do
  c=$(curl -sI -o /dev/null -m 15 -w '%{http_code}' "$u" || true)
  printf "%-26s %s\n" "$u" "$([ "$c" = 000 ] && echo blocked || echo "ok ($c)")"
  [ "$c" = 000 ] && stop "no internet to $u on this node; submit on a GPU node (see the header)"
done

echo "== training script (third_party/train_dreambooth_lora.py)"
echo "$SCRIPT_SHA  $HERE/third_party/train_dreambooth_lora.py" | sha256sum -c --quiet || stop "the training script differs from diffusers v0.43.0"
echo "unchanged diffusers v0.43.0 file: PASS"

echo "== environment $SD_ENV (PyTorch from $CP2_ENV; nothing is installed into $CP2_ENV)"
[ -x "$CP2_ENV/bin/python" ] || stop "classifier environment not found: $CP2_ENV"
mkdir -p "$DATA"
"$CP2_ENV/bin/python" -m pip freeze > "$DATA/cp2_env_before_setup.txt"
[ -x "$SD_ENV/bin/python" ] || "$CP2_ENV/bin/python" -m venv --system-site-packages "$SD_ENV"
"$SD_ENV/bin/python" -m pip install --no-cache-dir --quiet -r "$HERE/requirements_sd.txt" || stop "pip install failed"
"$CP2_ENV/bin/python" -m pip freeze > "$DATA/cp2_env_after_setup.txt"
cmp -s "$DATA/cp2_env_before_setup.txt" "$DATA/cp2_env_after_setup.txt" || stop "the package list of $CP2_ENV changed"
echo "$CP2_ENV unchanged: PASS"
"$SD_ENV/bin/python" -m pip freeze --path "$("$SD_ENV/bin/python" -c 'import site; print(site.getsitepackages()[0])')" > "$DATA/sd_env_packages.txt"
"$SD_ENV/bin/python" - "$HERE/requirements_sd.txt" <<'EOF' || stop "package versions differ from requirements_sd.txt"
import importlib.metadata as md, sys, torch, torchvision
pins = dict(line.strip().split('==') for line in open(sys.argv[1]) if '==' in line and not line.startswith('#'))
wrong = {name: (want, md.version(name)) for name, want in pins.items() if md.version(name) != want}
print('torch', torch.__version__, '| torchvision', torchvision.__version__, '| CUDA build', torch.version.cuda)
print('pinned packages:', ', '.join(f'{k} {v}' for k, v in pins.items()))
assert not wrong, f'version differs: {wrong}'
assert torch.__version__.startswith('2.12.1'), 'expected the torch 2.12.1 of ~/envs/cp2'
import diffusers, peft, transformers, accelerate  # import check
print('imports: PASS')
EOF

echo "== Stable Diffusion 1.5 weights -> $MODELS"
"$SD_ENV/bin/python" "$HERE/download_sd15.py" --models "$MODELS" || stop "download or check of the weights failed"

echo "== 512 x 512 training images"
MANIFEST="$DATA/images_512_manifest.csv"
if [ ! -f "$MANIFEST" ]; then
  [ -f "$ARCHIVE" ] || stop "no images yet and no archive at $ARCHIVE (upload cp2_synthesis_512.tar first)"
  echo "Unpacking $ARCHIVE ($(du -h "$ARCHIVE" | cut -f1)) into $PROJECT"
  tar -xf "$ARCHIVE" -C "$PROJECT"
fi
[ -f "$MANIFEST" ] || stop "manifest missing after unpacking: $MANIFEST"
expected=$(tail -n +2 "$MANIFEST" | wc -l)
[ "$expected" = 2453 ] || stop "manifest has $expected rows, expected 2453"
( cd "$PROJECT" && tail -n +2 "$MANIFEST" | awk -F, '{print $17"  "$14}' | sha256sum -c --quiet ) || stop "images missing or different from the manifest (listed above)"
echo "all $expected images match the manifest SHA-256: PASS"
df -h "$HOME" | tail -1
echo "SETUP SD PASS | $(date)"
