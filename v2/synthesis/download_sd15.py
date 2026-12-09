"""Download Stable Diffusion 1.5 (diffusers format, float32 safetensors) at a fixed commit and build the model
folder the LoRA training uses. Runs inside hpc/setup_sd.sbatch (a compute node, not the login node):

    ~/envs/sd/bin/python ~/CP2/v2/synthesis/download_sd15.py

Writes:
  ~/models/stable-diffusion-v1-5/          the listed files, unchanged (about 4.3 GB)
  ~/models/sd15_lora_base/                 links to those folders and a model_index.json without the safety
                                           checker and feature extractor (they are not downloaded; the checker
                                           blacks out images it flags, which must never touch fundus images)
  ~/models/stable-diffusion-v1-5_download.json   commit, file sizes and SHA-256, library versions
Running it again checks the files and rebuilds the link folder; files already complete are not downloaded again.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = 'stable-diffusion-v1-5/stable-diffusion-v1-5'
REVISION = '451f4fe16113bff5a5d2269ed5ad43b0592e9a14'  # repository state of 7 Sep 2024 (latest on 10 Dec 2026)
FILES = ['model_index.json', 'scheduler/scheduler_config.json',
         'text_encoder/config.json', 'text_encoder/model.safetensors',
         'tokenizer/merges.txt', 'tokenizer/special_tokens_map.json', 'tokenizer/tokenizer_config.json', 'tokenizer/vocab.json',
         'unet/config.json', 'unet/diffusion_pytorch_model.safetensors',
         'vae/config.json', 'vae/diffusion_pytorch_model.safetensors']
COMPONENTS = ['scheduler', 'text_encoder', 'tokenizer', 'unet', 'vae']
LEFT_OUT = ('safety_checker', 'feature_extractor')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 22), b''):
            digest.update(block)
    return digest.hexdigest()


def download(target):
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=REPO, revision=REVISION, allow_patterns=FILES, local_dir=str(target), token=False)


def check_files(target):
    """Every listed file is present and complete; safetensors headers and every tensor shape can be read."""
    from safetensors import safe_open
    record = {}
    for name in FILES:
        path = target / name
        require(path.is_file() and path.stat().st_size > 0, f'Missing or empty after download: {name}')
        if name.endswith('.safetensors'):
            with safe_open(str(path), framework='pt') as tensors:
                count = sum(1 for _ in tensors.keys())
            require(count > 0, f'No tensors in {name}')
        record[name] = {'bytes': path.stat().st_size, 'sha256': file_sha(path)}
    extra = [p.relative_to(target).as_posix() for p in target.rglob('*')
             if p.is_file() and '.cache' not in p.parts and p.relative_to(target).as_posix() not in FILES]
    require(not extra, f'Unexpected files in {target}: {extra[:5]}')
    return record


def make_lora_base(source, dest):
    """Model folder for training and generation: the downloaded component folders (links, not copies) and a
    model_index.json without the safety checker and feature extractor."""
    index = json.loads((source / 'model_index.json').read_text(encoding='utf-8'))
    require(all(c in index for c in COMPONENTS), 'model_index.json lacks a pipeline component.')
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for component in COMPONENTS:
        os.symlink(os.path.relpath(source / component, dest), dest / component, target_is_directory=True)
    for key in LEFT_OUT:
        index.pop(key, None)
    index['requires_safety_checker'] = False
    (dest / 'model_index.json').write_text(json.dumps(index, indent=2) + '\n', encoding='utf-8')
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--models', type=Path, default=Path.home() / 'models', help='folder for the weights (default ~/models)')
    parser.add_argument('--skip-download', action='store_true', help='only check the files and rebuild the link folder')
    args = parser.parse_args()
    try:
        source = args.models / 'stable-diffusion-v1-5'
        dest = args.models / 'sd15_lora_base'
        source.mkdir(parents=True, exist_ok=True)
        if not args.skip_download:
            print(f'Downloading {REPO} @ {REVISION[:12]} ({len(FILES)} files) -> {source}', flush=True)
            download(source)
        record = check_files(source)
        index = make_lora_base(source, dest)
        import diffusers, huggingface_hub, transformers
        summary = {'repo': REPO, 'revision': REVISION, 'created_utc': datetime.now(timezone.utc).isoformat(),
                   'files': record, 'total_bytes': sum(v['bytes'] for v in record.values()),
                   'lora_base': str(dest), 'lora_base_model_index': index,
                   'left_out': list(LEFT_OUT), 'licence': 'CreativeML OpenRAIL-M',
                   'versions': {'huggingface_hub': huggingface_hub.__version__, 'diffusers': diffusers.__version__,
                                'transformers': transformers.__version__, 'python': sys.version.split()[0]}}
        out = args.models / 'stable-diffusion-v1-5_download.json'
        out.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
        print(f"SD 1.5 WEIGHTS: PASS | {len(record)} files | {summary['total_bytes'] / 2**30:.2f} GiB | "
              f"unet sha256 {record['unet/diffusion_pytorch_model.safetensors']['sha256'][:16]}...")
        print(f'Training/generation folder (no safety checker): {dest}\nRecord: {out}')
        return 0
    except Exception as exc:
        print(f'SD 1.5 WEIGHTS STOPPED | {type(exc).__name__}: {exc}', flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
