r"""Image-to-image (img2img) images from real training images with the grade LoRAs, for the grade check or a pool.

    check: ~/envs/sd/bin/python ~/CP2/v2/synthesis/img2img_generate.py --out <folder> --runs <run> [<run> ...] \
               --checkpoint 1000 --strengths 0.25 0.5 0.75 --images 100 --first-seed 2000
    pool:  ~/envs/sd/bin/python ~/CP2/v2/synthesis/img2img_generate.py --pool --out <folder> --runs <run> \
               --checkpoint 1000 --strengths <one strength> --images <n> --first-seed 10000

Grade 1 failed every text-to-image grade check (jobs 9394 and 9426), so its images are made from the real grade-1
training images instead: each source image (the 512 x 512 copy the LoRA was trained on) is noised to a fraction of
the diffusion process (the strength) and denoised again with Stable Diffusion 1.5, the grade's LoRA and the run's
instance prompt, as in SDEdit (Meng et al., 2022) and DA-Fusion (Trabucco et al., 2024). A low strength keeps the
image close to its source, a high strength gives a new image (strength 1.0 is close to text-to-image). DA-Fusion
draws the strength from {0.25, 0.5, 0.75, 1.0}; 1.0 is left out here because the text-to-image checks already
cover it. Sampling as in the grade check: 30 steps, of which the img2img pipeline runs the last int(strength x 30)
(7, 15 and 22 at 0.25, 0.5 and 0.75), guidance 7.5, the model's own scheduler.

Source images: the grade's training images (from the LoRA run's manifest, never validation or test), in a fixed
random order (numpy default_rng(42)). Image k uses source k (check) or source k mod the number of sources (pool), with
seed first-seed + k, so the same source and seed are used at every strength (paired comparison).

check  every run (one per grade, the same checkpoint) at every strength; at most one image per source. The step
       column of generated.csv holds strength x 1000, because grade_check_classify.py compares sets by that column;
       the checkpoint is in its own column. img2img_decide.py then applies the strength rule.
pool   one run, one strength, any number of images; the step column holds the checkpoint, so final_filter.py reads the
       pool like a text-to-image pool.

Copy check as in grade_check_generate.py (DenseNet121 ImageNet features, cosine to every training image of the grade),
plus the cosine to the image's own source. Outputs in --out: one folder per set, generated.csv,
generate_summary.json. Nothing is overwritten.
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

import grade_check_generate as gg
import preview_lora as pl

require = pl.require
file_sha = pl.file_sha
FIELDS = gg.FIELDS + ['checkpoint', 'strength', 'source_id', 'source_cosine']
SOURCE_ORDER_SEED = 42


def source_order(settings):
    """The grade's training image names in the fixed random order."""
    grade = int(settings['grade'])
    with open(settings['manifest'], encoding='utf-8', newline='') as stream:
        ids = sorted(r['id_code'] for r in csv.DictReader(stream) if int(r['diagnosis']) == grade)
    return [ids[i] for i in np.random.default_rng(SOURCE_ORDER_SEED).permutation(len(ids))]


def open_source(settings, image_id, size):
    with Image.open(Path(settings['images_dir']) / f'{image_id}.png') as source:
        source.load()
        image = source.convert('RGB')
    require(image.size[0] == image.size[1], f'{image_id}: source image is not square.')
    return image if image.size == (size, size) else image.resize((size, size), Image.Resampling.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True, help='new folder (may exist, but without images)')
    parser.add_argument('--runs', type=Path, nargs='+', required=True, help='LoRA run folders, one per grade')
    parser.add_argument('--checkpoint', type=int, required=True, help='LoRA checkpoint step, the same for every run')
    parser.add_argument('--strengths', type=float, nargs='+', required=True, help='img2img strengths (0-1)')
    parser.add_argument('--pool', action='store_true', help='one run and one strength; sources are reused in turn')
    parser.add_argument('--images', type=int, default=100, help='images per grade and strength')
    parser.add_argument('--first-seed', type=int, default=2000)
    parser.add_argument('--batch', type=int, default=10)
    parser.add_argument('--sampling-steps', type=int, default=30)
    parser.add_argument('--guidance', type=float, default=7.5)
    parser.add_argument('--size', type=int, default=512)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    started = time.perf_counter()
    try:
        import diffusers
        from diffusers import StableDiffusionImg2ImgPipeline
        require(args.images >= 1 and args.batch >= 1 and args.sampling_steps >= 1 and args.first_seed >= 0
                and args.guidance >= 1.0 and args.size % 8 == 0, 'Invalid image count, batch, seed, steps, guidance or size.')
        strengths = sorted(set(args.strengths))
        require(len(strengths) == len(args.strengths) and all(0 < s < 1 for s in strengths),
                'Strengths must be distinct and between 0 and 1.')
        require(all(int(s * args.sampling_steps) >= 1 for s in strengths), 'A strength gives no sampling step.')
        per_mille = {s: int(round(s * 1000)) for s in strengths}
        require(len(set(per_mille.values())) == len(strengths), 'Strengths must differ by at least 0.001.')
        runs = [gg.load_run(r) for r in args.runs]
        grades = [int(s['grade']) for _, s in runs]
        require(len(set(grades)) == len(grades), f'One run per grade; got grades {grades}.')
        require(not args.pool or (len(runs) == 1 and len(strengths) == 1), 'A pool takes one run and one strength.')
        model_dirs = {s['model_dir'] for _, s in runs}
        require(len(model_dirs) == 1, 'All runs must use the same base model folder.')
        out = args.out.resolve()
        out.mkdir(parents=True, exist_ok=True)
        require(not (out / 'generated.csv').exists() and not any(out.glob('g[0-9]_*')),
                f'{out} already holds generated images; use a new folder.')
        weights_dir, sources = {}, {}
        for run, settings in runs:
            available = dict(pl.checkpoints(run, settings))
            require(args.checkpoint in available and available[args.checkpoint] is not None,
                    f'{run.name}: no checkpoint for step {args.checkpoint}.')
            weights_dir[run] = available[args.checkpoint]
            sources[run] = source_order(settings)
            require(args.pool or args.images <= len(sources[run]),
                    f'{run.name}: {args.images} images per set but only {len(sources[run])} source images.')

        device = torch.device('cuda' if args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available()) else 'cpu')
        require(device.type == 'cpu' or torch.cuda.is_available(), 'CUDA unavailable.')
        dtype = torch.float16 if device.type == 'cuda' else torch.float32
        seeds = list(range(args.first_seed, args.first_seed + args.images))
        mode = 'pool' if args.pool else 'check'
        print(f'Img2img {mode} | grades {sorted(grades)} | checkpoint {args.checkpoint} | strengths {strengths} | '
              f'seeds {seeds[0]}-{seeds[-1]} ({len(seeds)} per grade and strength) | {args.sampling_steps} sampling steps '
              f'x strength, guidance {args.guidance} | {args.size} x {args.size} | device {device.type}', flush=True)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)

        extractor = pl.feature_model(device)
        pipe = StableDiffusionImg2ImgPipeline.from_pretrained(next(iter(model_dirs)), torch_dtype=dtype).to(device)
        pipe.set_progress_bar_config(disable=True)
        require(getattr(pipe, 'safety_checker', None) is None, 'The model folder must not load a safety checker.')

        rows, sets, run_records = [], [], []
        for run, settings in sorted(runs, key=lambda item: int(item[1]['grade'])):
            grade, prompt = int(settings['grade']), settings['instance_prompt']
            ids, train_feats = gg.training_features(extractor, settings, device)
            reference = gg.real_reference(train_feats)
            index = {image_id: k for k, image_id in enumerate(ids)}
            order = sources[run]
            used = [order[k % len(order)] for k in range(len(seeds))]
            print(f'  grade {grade} | "{prompt}" | {len(ids)} training images ({len(set(used))} used as sources) | '
                  f'real-real nearest: median {reference["p50"]:.4f}, 99th percentile {reference["p99"]:.4f}', flush=True)
            weights = weights_dir[run] / 'pytorch_lora_weights.safetensors'
            lora_sha = file_sha(weights)
            run_records.append({'run': str(run), 'grade': grade, 'prompt': prompt,
                                'run_settings_sha256': file_sha(run / 'run_settings.json'), 'training_images': len(ids),
                                'real_real_nearest_reference': reference,
                                'checkpoints': {str(args.checkpoint): {'weights': str(weights), 'sha256': lora_sha}},
                                'source_order': order})
            pipe.load_lora_weights(str(weights_dir[run]), weight_name='pytorch_lora_weights.safetensors')
            for strength in strengths:
                t0 = time.perf_counter()
                step = args.checkpoint if args.pool else per_mille[strength]
                folder = out / (f'g{grade}_s{step:05d}' if args.pool else f'g{grade}_strength{per_mille[strength]:03d}')
                folder.mkdir()
                best_all, own_all = [], []
                for start in range(0, len(seeds), args.batch):
                    chunk = seeds[start:start + args.batch]
                    chunk_sources = used[start:start + args.batch]
                    inputs = [open_source(settings, s, args.size) for s in chunk_sources]
                    generators = [torch.Generator(device=device).manual_seed(s) for s in chunk]
                    images = pipe(prompt=[prompt] * len(chunk), image=inputs, strength=strength, generator=generators,
                                  num_inference_steps=args.sampling_steps, guidance_scale=args.guidance).images
                    sims = pl.features(extractor, images, device) @ train_feats.T
                    best, where = sims.max(dim=1)
                    own = sims[torch.arange(len(chunk)), torch.tensor([index[s] for s in chunk_sources])]
                    for k, (seed, image) in enumerate(zip(chunk, images)):
                        path = folder / f'seed_{seed}.png'
                        image.save(path)
                        rows.append({'image_id': f'{folder.name}_seed{seed}', 'grade': grade, 'step': step,
                                     'seed': seed, 'file': path.relative_to(out).as_posix(), 'prompt': prompt,
                                     'width': image.width, 'height': image.height, 'png_sha256': file_sha(path),
                                     'lora_sha256': lora_sha, 'nearest_training_id': ids[int(where[k])],
                                     'max_cosine': round(float(best[k]), 6), 'checkpoint': args.checkpoint,
                                     'strength': strength, 'source_id': chunk_sources[k],
                                     'source_cosine': round(float(own[k]), 6)})
                    best_all.append(best)
                    own_all.append(own)
                best, own = torch.cat(best_all), torch.cat(own_all)
                seconds = time.perf_counter() - t0
                nearest_is_source = sum(r['nearest_training_id'] == r['source_id'] for r in rows[-len(seeds):])
                sets.append({'grade': grade, 'step': step, 'strength': strength, 'checkpoint': args.checkpoint,
                             'images': len(seeds), 'seconds': round(seconds, 1),
                             'seconds_per_image': round(seconds / len(seeds), 3),
                             'max_cosine_mean': float(best.mean()), 'max_cosine_max': float(best.max()),
                             'source_cosine_mean': float(own.mean()), 'nearest_is_source': int(nearest_is_source),
                             'above_real_median': int((best > reference['p50']).sum()),
                             'above_real_p99': int((best > reference['p99']).sum())})
                print(f'    strength {strength:.2f} | {len(seeds)} images in {seconds:.0f} s ({seconds / len(seeds):.2f} s per '
                      f'image) | nearest training image: mean {float(best.mean()):.4f}, max {float(best.max()):.4f}, '
                      f'is the source for {nearest_is_source} | above the real median {sets[-1]["above_real_median"]}, '
                      f'above the real 99th percentile {sets[-1]["above_real_p99"]}', flush=True)
            pipe.unload_lora_weights()

        with (out / 'generated.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        elapsed = time.perf_counter() - started
        summary = {'created_utc': datetime.now(timezone.utc).isoformat(), 'status': 'COMPLETE', 'kind': 'img2img',
                   'mode': mode, 'images': len(rows), 'grades': sorted(grades),
                   'steps': [args.checkpoint] if args.pool else [per_mille[s] for s in strengths],
                   'step_column': 'LoRA checkpoint' if args.pool else 'strength x 1000',
                   'checkpoint': args.checkpoint, 'strengths': strengths,
                   'seeds': [seeds[0], seeds[-1]], 'images_per_set': len(seeds),
                   'source_order': f'training images of the grade, sorted, permuted with numpy default_rng({SOURCE_ORDER_SEED}); '
                                   'image k uses source k mod the number of sources',
                   'sampling_steps': args.sampling_steps, 'guidance_scale': args.guidance, 'size': args.size,
                   'batch': args.batch, 'negative_prompt': None, 'pipeline': type(pipe).__name__,
                   'scheduler': type(pipe.scheduler).__name__,
                   'dtype': str(dtype).replace('torch.', ''), 'device': device.type,
                   'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                   'cuda_peak_allocated_mib': torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else None,
                   'model_dir': next(iter(model_dirs)), 'runs': run_records, 'sets': sets,
                   'features': 'torchvision DenseNet121 IMAGENET1K_V1, global average pool, cosine, 224 x 224 bicubic',
                   'versions': {'python': platform.python_version(), 'torch': torch.__version__,
                                'diffusers': diffusers.__version__},
                   'code_sha256': {Path(__file__).name: file_sha(__file__),
                                   'grade_check_generate.py': file_sha(HERE / 'grade_check_generate.py'),
                                   'preview_lora.py': file_sha(HERE / 'preview_lora.py')},
                   'elapsed_seconds': round(elapsed, 1)}
        (out / 'generate_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
        print(f'GENERATE DONE | {len(rows)} images in {elapsed / 60:.1f} min | {out}', flush=True)
        return 0
    except Exception as exc:
        print(f'GENERATE STOPPED | {type(exc).__name__}: {exc}', flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
