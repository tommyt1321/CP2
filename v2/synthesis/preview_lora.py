"""Preview images for every checkpoint of one LoRA run, with a copy check against that grade's training images.

    ~/envs/sd/bin/python ~/CP2/v2/synthesis/preview_lora.py --run <run folder>

hpc/train_lora.sbatch runs this after training. The run folder holds run_settings.json (grade, instance prompt,
model folder, image manifest) written by that job.

For step 0 (Stable Diffusion 1.5 without LoRA) and every checkpoint-N it draws the same images: seeds 0-7, the
instance prompt, 30 sampling steps, guidance scale 7.5, the model's own scheduler. Same seeds for every step, so
the differences between steps come from the training, not from the noise.

Copy check: cosine similarity of ImageNet DenseNet121 features (images resized to 224 x 224) between each preview
and every training image of the grade. Reference (real-real): for each training image of the grade, its most
similar other training image. A preview more similar to a training image than the 99th percentile of the
reference is flagged as a possible copy.

Outputs in <run>/previews/: step_XXXXX/seed_N.png, grid_step_XXXXX.jpg (8 previews with their similarity),
overview.jpg (one row per step), preview_similarity.csv, preview_summary.json.
"""
import argparse
import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

GRID_TILE, OVERVIEW_TILE = 256, 128


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1 has no size argument
        return ImageFont.load_default()


def feature_model(device):
    """DenseNet121 with ImageNet weights, global-average-pooled features (1024 per image), L2-normalised."""
    import torchvision
    model = torchvision.models.densenet121(weights=torchvision.models.DenseNet121_Weights.IMAGENET1K_V1)
    return model.features.eval().to(device)


@torch.no_grad()
def features(model, images, device, batch=32):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    out = []
    for start in range(0, len(images), batch):
        chunk = [np.asarray(im.convert('RGB').resize((224, 224), Image.Resampling.BICUBIC), dtype=np.float32) / 255.
                 for im in images[start:start + batch]]
        x = (torch.from_numpy(np.stack(chunk)).permute(0, 3, 1, 2) - mean) / std
        f = torch.nn.functional.relu(model(x.to(device)))
        f = torch.nn.functional.adaptive_avg_pool2d(f, 1).flatten(1).float().cpu()
        out.append(torch.nn.functional.normalize(f, dim=1))
    return torch.cat(out)


def checkpoints(run, settings):
    """(step, folder with pytorch_lora_weights.safetensors), step 0 = no LoRA."""
    found = []
    for folder in run.glob('checkpoint-*'):
        weights = folder / 'pytorch_lora_weights.safetensors'
        if folder.is_dir() and folder.name.split('-')[-1].isdigit() and weights.is_file():
            found.append((int(folder.name.split('-')[-1]), folder))
    found.sort()
    final = run / 'pytorch_lora_weights.safetensors'
    last_step = int(settings['max_train_steps'])
    if final.is_file() and (not found or found[-1][0] != last_step):
        found.append((last_step, run))
    return [(0, None)] + found


def label_tile(image, text, flagged):
    tile = image.convert('RGB').resize((GRID_TILE, GRID_TILE), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(tile)
    draw.rectangle((0, GRID_TILE - 20, GRID_TILE, GRID_TILE), fill='black')
    draw.text((4, GRID_TILE - 18), text, fill='red' if flagged else 'white', font=font(13))
    return tile


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, required=True, help='LoRA run folder (holds run_settings.json)')
    parser.add_argument('--seeds', type=int, default=8, help='number of previews per step (seeds 0..n-1)')
    parser.add_argument('--steps', type=int, default=30, help='sampling steps')
    parser.add_argument('--guidance', type=float, default=7.5, help='classifier-free guidance scale')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    started = time.perf_counter()
    try:
        from diffusers import DiffusionPipeline
        run = args.run.resolve()
        settings = json.loads((run / 'run_settings.json').read_text(encoding='utf-8'))
        device = torch.device('cuda' if args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available()) else 'cpu')
        dtype = torch.float16 if device.type == 'cuda' else torch.float32
        grade, prompt = int(settings['grade']), settings['instance_prompt']
        out = run / 'previews'
        out.mkdir(exist_ok=True)

        # training images of this grade and the real-real reference
        with open(settings['manifest'], encoding='utf-8', newline='') as stream:
            rows = [r for r in csv.DictReader(stream) if int(r['diagnosis']) == grade]
        require(len(rows) >= 2, f'Need at least 2 training images of grade {grade}.')
        images_dir = Path(settings['images_dir'])
        ids = [r['id_code'] for r in rows]
        extractor = feature_model(device)
        train_feats = features(extractor, [Image.open(images_dir / f'{i}.png') for i in ids], device)
        real = train_feats @ train_feats.T
        real.fill_diagonal_(-1.0)
        nearest_real = real.max(dim=1).values.numpy()
        reference = {f'p{q}': float(np.percentile(nearest_real, q)) for q in (50, 90, 95, 99)}
        reference['max'] = float(nearest_real.max())
        threshold = reference['p99']

        pipe = DiffusionPipeline.from_pretrained(settings['model_dir'], torch_dtype=dtype).to(device)
        pipe.set_progress_bar_config(disable=True)
        require(getattr(pipe, 'safety_checker', None) is None, 'The model folder must not load a safety checker.')
        seeds = list(range(args.seeds))
        rows_out, per_step, overview_rows = [], [], []
        print(f'Grade {grade} | prompt "{prompt}" | {len(ids)} training images | copy flag above {threshold:.4f} '
              f'(99th percentile real-real) | device {device.type}', flush=True)
        for step, folder in checkpoints(run, settings):
            t0 = time.perf_counter()
            lora_sha = None
            if folder is not None:
                weights = folder / 'pytorch_lora_weights.safetensors'
                lora_sha = file_sha(weights)
                pipe.load_lora_weights(str(folder), weight_name='pytorch_lora_weights.safetensors')
            generators = [torch.Generator(device=device).manual_seed(s) for s in seeds]
            images = pipe(prompt=[prompt] * len(seeds), generator=generators, num_inference_steps=args.steps,
                          guidance_scale=args.guidance).images
            if folder is not None:
                pipe.unload_lora_weights()
            step_dir = out / f'step_{step:05d}'
            step_dir.mkdir(exist_ok=True)
            feats = features(extractor, images, device)
            sims = feats @ train_feats.T
            best, where = sims.max(dim=1)
            tiles, small = [], []
            for k, (seed, image) in enumerate(zip(seeds, images)):
                path = step_dir / f'seed_{seed}.png'
                image.save(path)
                flagged = bool(best[k] > threshold)
                rows_out.append({'step': step, 'seed': seed, 'file': path.relative_to(run).as_posix(),
                                 'nearest_training_id': ids[int(where[k])], 'max_cosine': round(float(best[k]), 6),
                                 'copy_flag': flagged, 'lora_sha256': lora_sha or ''})
                tiles.append(label_tile(image, f'seed {seed} | {float(best[k]):.3f}' + (' COPY?' if flagged else ''), flagged))
                small.append(image.convert('RGB').resize((OVERVIEW_TILE, OVERVIEW_TILE), Image.Resampling.LANCZOS))
            columns = 4
            grid = Image.new('RGB', (columns * GRID_TILE, 28 + GRID_TILE * ((len(tiles) + columns - 1) // columns)), 'white')
            ImageDraw.Draw(grid).text((6, 6), f'grade {grade} | step {step} | {prompt}', fill='black', font=font(15))
            for k, tile in enumerate(tiles):
                grid.paste(tile, ((k % columns) * GRID_TILE, 28 + (k // columns) * GRID_TILE))
            grid.save(out / f'grid_step_{step:05d}.jpg', quality=90)
            overview_rows.append((step, small))
            flagged_n = int((best > threshold).sum())
            per_step.append({'step': step, 'max_cosine_mean': float(best.mean()), 'max_cosine_max': float(best.max()),
                             'flagged': flagged_n, 'previews': len(seeds), 'lora_sha256': lora_sha,
                             'seconds': round(time.perf_counter() - t0, 1)})
            print(f'  step {step:5d} | most similar training image: mean {float(best.mean()):.4f}, max {float(best.max()):.4f} | '
                  f'flagged {flagged_n}/{len(seeds)} | {per_step[-1]["seconds"]:.0f} s', flush=True)

        width = 90 + OVERVIEW_TILE * len(seeds)
        overview = Image.new('RGB', (width, OVERVIEW_TILE * len(overview_rows)), 'white')
        draw = ImageDraw.Draw(overview)
        for r, (step, small) in enumerate(overview_rows):
            draw.text((6, r * OVERVIEW_TILE + OVERVIEW_TILE // 2 - 8), f'step {step}', fill='black', font=font(14))
            for k, tile in enumerate(small):
                overview.paste(tile, (90 + k * OVERVIEW_TILE, r * OVERVIEW_TILE))
        overview.save(out / 'overview.jpg', quality=88)
        with (out / 'preview_similarity.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows_out[0]))
            writer.writeheader()
            writer.writerows(rows_out)
        summary = {'created_utc': datetime.now(timezone.utc).isoformat(), 'grade': grade, 'prompt': prompt,
                   'training_images': len(ids), 'seeds': seeds, 'sampling_steps': args.steps, 'guidance_scale': args.guidance,
                   'scheduler': type(pipe.scheduler).__name__, 'dtype': str(dtype).replace('torch.', ''), 'device': device.type,
                   'features': 'torchvision DenseNet121 IMAGENET1K_V1, global average pool, cosine, 224 x 224 bicubic',
                   'real_real_nearest_reference': reference, 'copy_flag_threshold': threshold, 'per_step': per_step,
                   'elapsed_seconds': round(time.perf_counter() - started, 1)}
        (out / 'preview_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
        print(f'PREVIEW: DONE | {len(per_step)} steps | {out}')
        return 0
    except Exception as exc:
        print(f'PREVIEW STOPPED | {type(exc).__name__}: {exc}', flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
