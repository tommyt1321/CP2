r"""Diagnosis, part 1: can the Stable Diffusion 1.5 autoencoder carry the signs of each DR grade?

    ~/envs/sd/bin/python ~/CP2/v2/synthesis/vae_check.py --out <folder> --model-dir <Stable Diffusion 1.5 folder>

Stable Diffusion draws an image in the latent space of its autoencoder (8 times smaller than the image in height and
width: 64 x 64 for 512 x 512) and decodes it at the end. A sign that the autoencoder cannot reproduce cannot appear in
any generated image, however the LoRA is trained. This script measures that on REAL images: every validation image
(not used to train the classifiers or the LoRAs) is

  resampled   384 -> 512 with Pillow LANCZOS (the generator's size), and
  vae         the same 512 image encoded (mean of the latent distribution) and decoded again.

vae_check_grade.py then grades both versions with the Exp 1 classifiers. Both versions are resized back to 384 the
same way before grading, so a difference between them comes from the autoencoder alone. Precision as in the
generation jobs: the decoder runs in float16 on the GPU (the encoder in float32, which the generation does not use).

Outputs in --out: resampled/<id>.png, vae/<id>.png, vae_images.csv (one row per image: grade, hashes, peak
signal-to-noise ratio between the two versions), vae_summary.json. Validation images are only read; the test split is
never read.
"""
import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent
FIELDS = ['id_code', 'diagnosis', 'source_sha256', 'resampled_file', 'resampled_sha256', 'vae_file', 'vae_sha256', 'psnr_db']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def psnr(a, b):
    """Peak signal-to-noise ratio in dB between two uint8 images (infinite for identical images)."""
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return math.inf if mse == 0 else 10. * math.log10(255. ** 2 / mse)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True, help='new folder for this check')
    parser.add_argument('--model-dir', type=Path, required=True, help='Stable Diffusion 1.5 folder (with vae/)')
    parser.add_argument('--root', type=Path, default=PROJECT_ROOT, help='project root (default: folder above v2/)')
    parser.add_argument('--images-csv', type=Path, default=Path('environment/data_audit/split_v1/validation_v1.csv'),
                        help='split file whose images are used (default: the validation split)')
    parser.add_argument('--size', type=int, default=512, help='generator image size')
    parser.add_argument('--batch', type=int, default=1,
                        help='images per autoencoder call (default 1, so no result depends on which images share a batch)')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    started = time.perf_counter()
    try:
        from diffusers import AutoencoderKL
        import diffusers
        root = args.root.resolve()
        split_file = args.images_csv if args.images_csv.is_absolute() else root / args.images_csv
        require(split_file.is_file(), f'Split file not found: {split_file}')
        require('test' not in split_file.name, 'The test split is never used here.')
        with open(split_file, encoding='utf-8', newline='') as stream:
            rows = [{'id_code': r['id_code'], 'diagnosis': int(r['diagnosis'])} for r in csv.DictReader(stream)]
        require(rows and len({r['id_code'] for r in rows}) == len(rows), 'The split file needs unique image IDs.')
        require(args.size % 8 == 0 and args.batch >= 1, 'Invalid size or batch.')
        out = args.out.resolve()
        require(not out.exists() or not any(out.iterdir()), f'{out} is not empty; use a new folder.')
        (out / 'resampled').mkdir(parents=True)
        (out / 'vae').mkdir()

        device = torch.device('cuda' if args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available()) else 'cpu')
        require(device.type == 'cpu' or torch.cuda.is_available(), 'CUDA unavailable.')
        decode_dtype = torch.float16 if device.type == 'cuda' else torch.float32
        encoder = AutoencoderKL.from_pretrained(args.model_dir, subfolder='vae', torch_dtype=torch.float32).to(device).eval()
        decoder = AutoencoderKL.from_pretrained(args.model_dir, subfolder='vae', torch_dtype=decode_dtype).to(device).eval()
        factor = 2 ** (len(encoder.config.block_out_channels) - 1)
        print(f'Autoencoder check | {len(rows)} images from {split_file.name} | {args.size} x {args.size} -> latent '
              f'{args.size // factor} x {args.size // factor} (factor {factor}) | encoder float32, decoder '
              f'{str(decode_dtype).replace("torch.", "")} | device {device.type}', flush=True)

        records = []
        with torch.no_grad():
            for start in range(0, len(rows), args.batch):
                chunk = rows[start:start + args.batch]
                arrays = []
                for r in chunk:
                    source = root / 'processed_images_384_v1' / f"{r['id_code']}.png"
                    with Image.open(source) as image:
                        image.load()
                        require(image.mode == 'RGB' and image.size == (384, 384), f"{r['id_code']}: expected an RGB 384 x 384 image.")
                        up = image.resize((args.size, args.size), Image.Resampling.LANCZOS)
                    r['source_sha256'] = file_sha(source)
                    path = out / 'resampled' / f"{r['id_code']}.png"
                    up.save(path)
                    r['resampled_file'] = path.relative_to(out).as_posix()
                    r['resampled_sha256'] = file_sha(path)
                    arrays.append(np.asarray(up))
                x = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).contiguous().to(device, torch.float32) / 127.5 - 1.
                latent = encoder.encode(x).latent_dist.mode()
                y = decoder.decode(latent.to(decode_dtype)).sample.float()
                require(bool(torch.isfinite(y).all()), 'The decoder returned non-finite values.')
                y = ((y.clamp(-1., 1.) + 1.) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
                for r, a, b in zip(chunk, arrays, y):
                    path = out / 'vae' / f"{r['id_code']}.png"
                    Image.fromarray(b).save(path)
                    r['vae_file'] = path.relative_to(out).as_posix()
                    r['vae_sha256'] = file_sha(path)
                    r['psnr_db'] = round(psnr(a, b), 4)
                    records.append(r)
                print(f'  {len(records)}/{len(rows)} images', flush=True)

        with open(out / 'vae_images.csv', 'w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(records)
        per_grade = {}
        for g in range(5):
            values = np.array([r['psnr_db'] for r in records if r['diagnosis'] == g])
            if len(values):
                per_grade[str(g)] = {'images': int(len(values)), 'psnr_mean': float(values.mean()),
                                     'psnr_min': float(values.min()), 'psnr_max': float(values.max())}
        seconds = time.perf_counter() - started
        summary = {'status': 'DONE', 'created_utc': datetime.now(timezone.utc).isoformat(), 'images': len(records),
                   'split_file': str(split_file), 'split_sha256': file_sha(split_file), 'model_dir': str(args.model_dir),
                   'vae_weights_sha256': {p.name: file_sha(p) for p in sorted((args.model_dir / 'vae').glob('*.safetensors'))},
                   'size': args.size, 'latent_size': args.size // factor, 'downsampling_factor': factor,
                   'encoder_dtype': 'float32', 'decoder_dtype': str(decode_dtype).replace('torch.', ''),
                   'latent': 'mean of the latent distribution (no sampling)', 'resize': 'Pillow LANCZOS 384 -> size',
                   'psnr_db_per_grade': per_grade, 'device': device.type,
                   'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                   'versions': {'python': platform.python_version(), 'torch': torch.__version__,
                                'diffusers': diffusers.__version__}, 'seconds': round(seconds, 1)}
        (out / 'vae_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print('PSNR between resampled and decoded image (dB), per grade: ' + ' | '.join(
            f"g{g} {v['psnr_mean']:.2f} (min {v['psnr_min']:.2f})" for g, v in per_grade.items()))
        print(f'VAE CHECK DONE | {len(records)} images in {seconds / 60:.1f} min | {out}', flush=True)
        return 0
    except Exception as exc:
        print(f'VAE CHECK STOPPED | {type(exc).__name__}: {exc}', flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
