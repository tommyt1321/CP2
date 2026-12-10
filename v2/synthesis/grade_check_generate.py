r"""Grade check, part 1: images from the shortlisted checkpoints of the grade LoRAs.

    ~/envs/sd/bin/python ~/CP2/v2/synthesis/grade_check_generate.py --out <folder> --runs <run folder> [<run folder> ...]

hpc/grade_check.sbatch runs this and then grade_check_classify.py, which grades the images with the Exp 1
classifiers. The question is whether each grade's LoRA draws images that classifiers trained on real training
images recognise as that grade, and at which checkpoint.

For every run (one per grade) and every chosen checkpoint (default 1000, 1500 and 2000: the previews showed
framing artifacts at 500 and a collapse towards one style from about 2500) it draws the same seeds (default
1000-1099; the previews used 0-7) with the run's own instance prompt, 30 sampling steps and guidance scale 7.5
(the preview settings), at 512 x 512, with the model's own scheduler. The same seeds for every grade and
checkpoint make the comparisons paired: the starting noise is the same, only the LoRA differs.

Copy check as in preview_lora.py: cosine similarity of ImageNet DenseNet121 features between each image and every
training image of its grade, and the real-real reference (each training image's most similar other training
image of the grade). It is only recorded here; no image is removed.

Outputs in --out: g<grade>_s<step>/seed_<seed>.png (as generated), generated.csv (one row per image),
generate_summary.json. Nothing is overwritten: the script stops if --out already holds generated images.
"""
import argparse
import csv
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np
import torch
from PIL import Image

import preview_lora as pl

require = pl.require
file_sha = pl.file_sha
FIELDS = ['image_id', 'grade', 'step', 'seed', 'file', 'prompt', 'width', 'height', 'png_sha256',
          'lora_sha256', 'nearest_training_id', 'max_cosine']


def load_run(path):
    run = Path(path).resolve()
    settings = json.loads((run / 'run_settings.json').read_text(encoding='utf-8'))
    require(int(settings['grade']) in (1, 2, 3, 4), f'{run.name}: grade must be 1-4.')
    return run, settings


def training_features(extractor, settings, device, chunk=64):
    """Features of the grade's training images (the 512 copies the LoRA was trained on), opened a chunk at a time."""
    grade = int(settings['grade'])
    with open(settings['manifest'], encoding='utf-8', newline='') as stream:
        ids = [r['id_code'] for r in csv.DictReader(stream) if int(r['diagnosis']) == grade]
    require(len(ids) >= 2, f'Need at least 2 training images of grade {grade}.')
    images_dir = Path(settings['images_dir'])
    parts = []
    for start in range(0, len(ids), chunk):
        images = []
        for image_id in ids[start:start + chunk]:
            with Image.open(images_dir / f'{image_id}.png') as source:
                source.load()
                images.append(source.copy())
        parts.append(pl.features(extractor, images, device))
    return ids, torch.cat(parts)


def real_reference(train_feats):
    """Each training image's most similar other training image of the grade (cosine)."""
    real = train_feats @ train_feats.T
    real.fill_diagonal_(-1.0)
    nearest = real.max(dim=1).values.numpy()
    reference = {f'p{q}': float(np.percentile(nearest, q)) for q in (1, 5, 50, 95, 99)}
    reference.update({'min': float(nearest.min()), 'max': float(nearest.max()), 'images': int(len(nearest))})
    return reference


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True, help='folder for this check (may exist, but without images)')
    parser.add_argument('--runs', type=Path, nargs='+', required=True, help='LoRA run folders, one per grade')
    parser.add_argument('--steps', type=int, nargs='+', default=[1000, 1500, 2000], help='checkpoints to use')
    parser.add_argument('--images', type=int, default=100, help='images per grade and checkpoint')
    parser.add_argument('--first-seed', type=int, default=1000, help='seeds first-seed .. first-seed + images - 1')
    parser.add_argument('--batch', type=int, default=10, help='images per pipeline call')
    parser.add_argument('--sampling-steps', type=int, default=30)
    parser.add_argument('--guidance', type=float, default=7.5)
    parser.add_argument('--size', type=int, default=512, help='image height and width')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    started = time.perf_counter()
    try:
        import diffusers
        from diffusers import DiffusionPipeline
        require(args.images >= 1 and args.batch >= 1 and args.sampling_steps >= 1 and args.first_seed >= 0
                and args.guidance >= 1.0 and args.size % 8 == 0, 'Invalid image count, batch, seed, steps, guidance or size.')
        steps = sorted(set(args.steps))
        require(len(steps) == len(args.steps) and all(s > 0 for s in steps), 'Checkpoints must be distinct and above 0.')
        runs = [load_run(r) for r in args.runs]
        grades = [int(s['grade']) for _, s in runs]
        require(len(set(grades)) == len(grades), f'One run per grade; got grades {grades}.')
        model_dirs = {s['model_dir'] for _, s in runs}
        require(len(model_dirs) == 1, 'All runs must use the same base model folder.')
        out = args.out.resolve()
        out.mkdir(parents=True, exist_ok=True)
        require(not (out / 'generated.csv').exists() and not any(out.glob('g[0-9]_s[0-9]*')),
                f'{out} already holds generated images; use a new folder.')
        found = {}
        for run, settings in runs:
            available = dict(pl.checkpoints(run, settings))
            missing = [s for s in steps if s not in available]
            require(not missing, f'{run.name}: no checkpoint for step(s) {missing}.')
            found[run] = {s: available[s] for s in steps}

        device = torch.device('cuda' if args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available()) else 'cpu')
        require(device.type == 'cpu' or torch.cuda.is_available(), 'CUDA unavailable.')
        dtype = torch.float16 if device.type == 'cuda' else torch.float32
        seeds = list(range(args.first_seed, args.first_seed + args.images))
        print(f'Grade check generation | grades {sorted(grades)} | checkpoints {steps} | seeds {seeds[0]}-{seeds[-1]} '
              f'({len(seeds)} per grade and checkpoint) | {args.sampling_steps} sampling steps, guidance {args.guidance} | '
              f'{args.size} x {args.size} | device {device.type}', flush=True)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)

        extractor = pl.feature_model(device)
        pipe = DiffusionPipeline.from_pretrained(next(iter(model_dirs)), torch_dtype=dtype).to(device)
        pipe.set_progress_bar_config(disable=True)
        require(getattr(pipe, 'safety_checker', None) is None, 'The model folder must not load a safety checker.')

        rows, sets, run_records = [], [], []
        for run, settings in sorted(runs, key=lambda item: int(item[1]['grade'])):
            grade, prompt = int(settings['grade']), settings['instance_prompt']
            ids, train_feats = training_features(extractor, settings, device)
            reference = real_reference(train_feats)
            print(f'  grade {grade} | "{prompt}" | {len(ids)} training images | real-real nearest: '
                  f'median {reference["p50"]:.4f}, 99th percentile {reference["p99"]:.4f}', flush=True)
            record = {'run': str(run), 'grade': grade, 'prompt': prompt,
                      'run_settings_sha256': file_sha(run / 'run_settings.json'), 'training_images': len(ids),
                      'real_real_nearest_reference': reference, 'checkpoints': {}}
            for step in steps:
                t0 = time.perf_counter()
                weights = found[run][step] / 'pytorch_lora_weights.safetensors'
                lora_sha = file_sha(weights)
                record['checkpoints'][str(step)] = {'weights': str(weights), 'sha256': lora_sha}
                pipe.load_lora_weights(str(found[run][step]), weight_name='pytorch_lora_weights.safetensors')
                folder = out / f'g{grade}_s{step:05d}'
                folder.mkdir()
                best_all = []
                for start in range(0, len(seeds), args.batch):
                    chunk = seeds[start:start + args.batch]
                    generators = [torch.Generator(device=device).manual_seed(s) for s in chunk]
                    images = pipe(prompt=[prompt] * len(chunk), generator=generators, height=args.size, width=args.size,
                                  num_inference_steps=args.sampling_steps, guidance_scale=args.guidance).images
                    sims = pl.features(extractor, images, device) @ train_feats.T
                    best, where = sims.max(dim=1)
                    for k, (seed, image) in enumerate(zip(chunk, images)):
                        path = folder / f'seed_{seed}.png'
                        image.save(path)
                        rows.append({'image_id': f'g{grade}_s{step:05d}_seed{seed}', 'grade': grade, 'step': step,
                                     'seed': seed, 'file': path.relative_to(out).as_posix(), 'prompt': prompt,
                                     'width': image.width, 'height': image.height, 'png_sha256': file_sha(path),
                                     'lora_sha256': lora_sha, 'nearest_training_id': ids[int(where[k])],
                                     'max_cosine': round(float(best[k]), 6)})
                    best_all.append(best)
                pipe.unload_lora_weights()
                best = torch.cat(best_all)
                seconds = time.perf_counter() - t0
                sets.append({'grade': grade, 'step': step, 'images': len(seeds), 'seconds': round(seconds, 1),
                             'seconds_per_image': round(seconds / len(seeds), 3),
                             'max_cosine_mean': float(best.mean()), 'max_cosine_max': float(best.max()),
                             'above_real_median': int((best > reference['p50']).sum()),
                             'above_real_p99': int((best > reference['p99']).sum())})
                print(f'    step {step:5d} | {len(seeds)} images in {seconds:.0f} s ({seconds / len(seeds):.2f} s per image) | '
                      f'nearest training image: mean {float(best.mean()):.4f}, max {float(best.max()):.4f} | '
                      f'above the real median {sets[-1]["above_real_median"]}, above the real 99th percentile '
                      f'{sets[-1]["above_real_p99"]}', flush=True)
            run_records.append(record)

        with (out / 'generated.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        elapsed = time.perf_counter() - started
        summary = {'created_utc': datetime.now(timezone.utc).isoformat(), 'status': 'COMPLETE', 'images': len(rows),
                   'grades': sorted(grades), 'steps': steps, 'seeds': [seeds[0], seeds[-1]], 'images_per_set': len(seeds),
                   'sampling_steps': args.sampling_steps, 'guidance_scale': args.guidance, 'size': args.size,
                   'batch': args.batch, 'negative_prompt': None, 'scheduler': type(pipe.scheduler).__name__,
                   'dtype': str(dtype).replace('torch.', ''), 'device': device.type,
                   'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                   'cuda_peak_allocated_mib': torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else None,
                   'model_dir': next(iter(model_dirs)), 'runs': run_records, 'sets': sets,
                   'features': 'torchvision DenseNet121 IMAGENET1K_V1, global average pool, cosine, 224 x 224 bicubic',
                   'versions': {'python': platform.python_version(), 'torch': torch.__version__,
                                'diffusers': diffusers.__version__},
                   'code_sha256': {Path(__file__).name: file_sha(__file__), 'preview_lora.py': file_sha(HERE / 'preview_lora.py')},
                   'elapsed_seconds': round(elapsed, 1)}
        (out / 'generate_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
        print(f'GENERATE DONE | {len(rows)} images in {elapsed / 60:.1f} min | {out}', flush=True)
        return 0
    except Exception as exc:
        print(f'GENERATE STOPPED | {type(exc).__name__}: {exc}', flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
