r"""Shortcut check for Exp 2a: does the look of the synthetic images move predictions towards grades 1, 3 and 4?

    ~/envs/cp2/bin/python ~/CP2/v2/synthesis/shortcut_check.py \
        --check environment/synthesis_v2/img2img_check/check_9465 --out environment/synthesis_v2/shortcut_check/<name>

Why. In the img2img check (job 9465) the optic disc was often "cracked" (dark lines in a bright disc) in the images
of every grade at strengths 0.5 and 0.75, the same artefact as the "shattered" disc of the text-to-image grade-4
images. Exp 2a added synthetic images to grades 1, 3 and 4 only (grade 1 by img2img at strength 0.75), so a model
trained on them could learn "synthetic look -> grade 1, 3 or 4" instead of lesions. The grade-2 images of the same
check have the same look, belong to a grade that received no synthetic images, and were never used for training.
If Exp 2a learned such a shortcut, it predicts grade 1, 3 or 4 for them more often than models trained without
synthetic images.

Images. The 300 grade-2 images of the check (seeds 2000-2099 at strengths 0.25, 0.5 and 0.75; a seed uses the same
real grade-2 training image as its source at every strength), prepared exactly like the Exp 2a synthetic training
images (final_filter.prepare with the background mask: LANCZOS 512 -> 384, pixels outside the inscribed circle set
to 0). Context only: the 100 source images (the real 384 x 384 training PNGs, hash-checked), graded the same way.

Models. The kept checkpoints evaluated on 16-17 Dec 2026, pinned by SHA-256 (MODELS below): Exp1_A3 (real images
only), Exp2a_A3 (+ 550 synthetic images of grades 1, 3 and 4) and Exp3_A3 (+ 550 copies of real images of grades 1,
3 and 4). Exp2a and Exp3 add the same rows per grade and use the same class weights; they differ only in whether the
extra rows are synthetic. Every image is prepared like a validation image (no augmentation; boundary-aware SLIC with
boundary weight 50) with the functions of grade_check_classify.py; before grading, the first 4 saved validation
images must give each model's saved validation logits back (within 1e-3).

Rule (fixed 18 Dec 2026, before any result):
  outcome    per image and model: the predicted grade is 1, 3 or 4 (the grades that received synthetic images);
  primary    the 300 grade-2 images; difference in the share with that outcome, Exp2a_A3 minus Exp3_A3;
  interval   95% percentile interval of a paired bootstrap that resamples the 100 sources (the three strengths of a
             source stay together, because they are not independent), 10,000 resamples, numpy default_rng(42);
  reading    lower bound > 0: shortcut supported (synthetic images move these images towards grades 1, 3 and 4 more
             than copies of real images do); interval contains 0: no evidence of a shortcut; upper bound < 0: the
             opposite direction (fewer grade 1, 3 or 4 predictions than with copies);
  secondary  Exp2a_A3 minus Exp1_A3 (the comparison proposed on 11 Dec 2026), same interval and reading;
  context    Exp3_A3 minus Exp1_A3; each strength on its own; the 100 source images; McNemar's exact test on the 300
             paired images (it treats the images as independent, so it is reported but not used for the reading).

Outputs in --out: predictions.csv (one row per image: set, strength, seed, source and, per model, the predicted grade
and the five probabilities), shortcut_summary.json, shortcut_report.txt and sheet_shortcut.jpg (seeds 2000-2007 at
every strength as graded, labelled with the three predictions). Validation images are read only for the
reproduction check; no test or IDRiD image is read.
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

import final_filter as ff
import grade_check_classify as gc

t2, t1, d, require = gc.t2, gc.t1, gc.d, gc.require

GRADE = 2                      # the check images used here; Exp 2a received no synthetic images of this grade
TARGETS = (1, 3, 4)            # the grades that received synthetic images in Exp 2a
STRENGTHS = (250, 500, 750)    # img2img strength x 1000 (the step column of the check)
FIRST_SEED = 2000
SEEDS = 100                    # images per strength, one source each
RESAMPLES = 10_000
BOOTSTRAP_SEED = 42
SHEET_SEEDS = 8
# name: run folder, kept epoch, SHA-256 of the kept checkpoint (as evaluated on 16-17 Dec 2026), extra training rows
MODELS = {
    'Exp1_A3': ('run_20261209_174545_aae753', 24,
                '6fe5931597ec6feca0befe37c8f1c1f05aa4dace40004d03dfa8506213ae2536', 'none'),
    'Exp2a_A3': ('run_20261212_062625_661b86', 8,
                 '61463dfd2af5b6d5c8affc9e6115a49ae663a0ea7bb7ddb2dc7a83404434fd02', 'synthetic'),
    'Exp3_A3': ('run_20261217_122654_ec1e58', 21,
                '7d2f3c6eb9a2eb8dc06485b86a60e81fd95dbfcf0de1a2a0d94965dc188908fe', 'copies'),
}
PRIMARY = ('Exp2a_A3', 'Exp3_A3')
SECONDARY = ('Exp2a_A3', 'Exp1_A3')
CONTEXT = ('Exp3_A3', 'Exp1_A3')
SHORT = {'Exp1_A3': 'E1', 'Exp2a_A3': 'E2a', 'Exp3_A3': 'E3'}


# ---------------------------------------------------------------- inputs
def check_images(check):
    """The grade-2 images of an img2img check, hash-checked, in seed-major order (rows of the outcome arrays = seeds)."""
    summary = json.loads((check / 'generate_summary.json').read_text(encoding='utf-8'))
    require(summary.get('status') == 'COMPLETE' and summary.get('kind') == 'img2img' and summary.get('mode') == 'check',
            f'{check.name}: not a complete img2img check.')
    require(set(STRENGTHS) <= set(summary.get('steps', [])) and summary.get('images_per_set') == SEEDS
            and summary.get('seeds') == [FIRST_SEED, FIRST_SEED + SEEDS - 1],
            f'{check.name}: expected strengths {[s / 1000 for s in STRENGTHS]} and seeds '
            f'{FIRST_SEED}-{FIRST_SEED + SEEDS - 1}.')
    with open(check / 'generated.csv', encoding='utf-8', newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if int(r['grade']) == GRADE and int(r['step']) in STRENGTHS]
    images, sources = [], {}
    for r in rows:
        seed, step = int(r['seed']), int(r['step'])
        require(FIRST_SEED <= seed < FIRST_SEED + SEEDS, f'{r["image_id"]}: unexpected seed {seed}.')
        path = check / r['file']
        require(path.is_file() and d.sha256(path) == r['png_sha256'], f'{path}: missing or changed.')
        require(sources.setdefault(seed, r['source_id']) == r['source_id'],
                f'Seed {seed} uses different source images at different strengths.')
        images.append({'id_code': r['image_id'], 'diagnosis': str(GRADE), 'path': path, 'seed': seed, 'step': step,
                       'strength': step / 1000, 'source_id': r['source_id'], 'png_sha256': r['png_sha256']})
    pairs = {(i['seed'], i['step']) for i in images}
    require(len(images) == len(pairs) == SEEDS * len(STRENGTHS),
            f'Expected every seed once at every strength ({SEEDS * len(STRENGTHS)} images); got {len(images)}.')
    require(len(set(sources.values())) == SEEDS, 'Every seed must have its own source image.')
    images.sort(key=lambda i: (i['seed'], i['step']))
    return summary, images, [sources[s] for s in sorted(sources)]


def source_rows(project, ids):
    """The source images as rows of the real training split (they must be grade-2 training images)."""
    train = {r['id_code']: r for r in project['rows']['train']}
    for image_id in ids:
        require(image_id in train and int(train[image_id]['diagnosis']) == GRADE,
                f'{image_id}: not a grade-{GRADE} training image.')
    return [train[image_id] for image_id in ids]


def extra_rows(summary):
    """The extra training rows a run used, from its training summary."""
    synthetic = int(summary.get('synthetic_images') or 0)
    copies = int(summary.get('oversampled_copies') or 0)
    require(not (synthetic and copies), 'A run with both synthetic images and copies is not expected.')
    return 'synthetic' if synthetic else 'copies' if copies else 'none'


def load_models(root, device):
    models = []
    for name, (run, epoch, sha, extra) in MODELS.items():
        path = root / 'environment/data_audit/training_v2' / run
        summary = json.loads((path / 'training_summary_v2.json').read_text(encoding='utf-8'))
        found = extra_rows(summary)
        require(found == extra, f'{name}: {run} was trained with extra rows "{found}", expected "{extra}".')
        m = gc.load_classifier(path, device)
        require(m['variant'] == 'A3' and m['best_epoch'] == epoch and m['checkpoint_sha256'] == sha,
                f'{name}: {run} is not the evaluated model (variant {m["variant"]}, epoch {m["best_epoch"]}, '
                f'checkpoint {m["checkpoint_sha256"][:12]}).')
        # grade_check_classify keys its outputs by 'variant'; the names keep the three A3 models apart
        m['architecture'], m['variant'], m['extra_rows'], m['name'] = m['variant'], name, extra, name
        models.append(m)
    return models


# ---------------------------------------------------------------- measures
def distribution(predictions):
    return [int((predictions == g).sum()) for g in range(5)]


def paired_interval(a, b):
    """Mean of a minus mean of b with a bootstrap that resamples the rows (sources) of the two arrays together."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    per_row = (a - b).mean(axis=1)
    rows = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(per_row), size=(RESAMPLES, len(per_row)))
    draws = per_row[rows].mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return float((a - b).mean()), float(low), float(high)


def reading(low, high):
    if low > 0:
        return 'shortcut supported'
    if high < 0:
        return 'opposite direction'
    return 'no evidence of a shortcut'


def compare(outcome, pair, columns=None):
    a, b = (outcome[n] if columns is None else outcome[n][:, columns] for n in pair)
    difference, low, high = paired_interval(a, b)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    return {'models': list(pair), 'images': int(a.size), 'share_first': float(a.mean()), 'share_second': float(b.mean()),
            'difference': difference, 'ci95': [low, high], 'reading': reading(low, high),
            'mcnemar': {'first_only': only_a, 'second_only': only_b, 'p_two_sided': gc.mcnemar_exact(only_a, only_b)}}


def fmt_cmp(c):
    lo, hi = c['ci95']
    return (f"{c['models'][0]} {c['share_first']:.3f} vs {c['models'][1]} {c['share_second']:.3f} | difference "
            f"{c['difference']:+.3f} [{lo:+.3f}, {hi:+.3f}] -> {c['reading']} | McNemar {c['mcnemar']['first_only']}/"
            f"{c['mcnemar']['second_only']}, p {gc.pvalue(c['mcnemar']['p_two_sided'])}")


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', type=Path, required=True, help='img2img check folder (img2img_generate.py --check)')
    parser.add_argument('--out', type=Path, required=True, help='new folder inside environment/synthesis_v2')
    parser.add_argument('--root', type=Path, default=gc.PROJECT_ROOT)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--map-workers', type=int, default=None)
    args = parser.parse_args()
    started = time.perf_counter()
    try:
        root = args.root.resolve()
        check = (args.check if args.check.is_absolute() else root / args.check).resolve()
        out = (args.out if args.out.is_absolute() else root / args.out).resolve()
        require((root / 'environment/synthesis_v2').resolve() in out.parents,
                'The output folder must be inside environment/synthesis_v2.')
        require(not out.exists() or not any(out.iterdir()), f'{out} is not empty; use a new folder.')
        device = torch.device('cuda' if args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available()) else 'cpu')
        require(device.type == 'cpu' or torch.cuda.is_available(), 'CUDA unavailable.')
        workers = t2.default_workers() if args.map_workers is None else args.map_workers
        torch.set_num_threads(min(4, torch.get_num_threads()))
        t1.seed_runtime(42)

        generation, images, source_ids = check_images(check)
        project = d.load_project(root)
        sources = source_rows(project, source_ids)
        print(f'Check {check.name}: {len(images)} grade-{GRADE} images ({SEEDS} seeds x strengths '
              f'{[s / 1000 for s in STRENGTHS]}), files match generated.csv | {len(sources)} source images, all grade-'
              f'{GRADE} training images', flush=True)

        models = load_models(root, device)
        names = [m['name'] for m in models]
        for m in models:
            print(f"  {m['name']}: {Path(m['run']).name}, epoch {m['best_epoch']}, extra training rows: "
                  f"{m['extra_rows']}, checkpoint {m['checkpoint_sha256'][:12]} (pinned)", flush=True)
        reproduction = gc.reproduction_check(models, root, workers, device)
        print('Reproduction check: logits equal the saved validation logits | max difference '
              + ', '.join(f'{n} {x:.1e}' for n, x in reproduction['max_abs_logit_difference'].items()), flush=True)

        synthetic = ff.PreparedFiles(images, True)
        real = d.AptosDataset(project, 'validation', seed=d.SEED, verify_file_hash=True)  # no augmentation
        real.rows = sources
        logits = {'synthetic': gc.logits_for(models, synthetic, workers, device),
                  'source': gc.logits_for(models, real, workers, device)}
        probs = {s: {n: torch.softmax(torch.from_numpy(v[n]), -1).numpy() for n in names} for s, v in logits.items()}
        pred = {s: {n: p.argmax(1) for n, p in v.items()} for s, v in probs.items()}

        # ---- measures
        shape = (SEEDS, len(STRENGTHS))
        outcome = {n: np.isin(pred['synthetic'][n], TARGETS).reshape(shape) for n in names}
        grades = {n: pred['synthetic'][n].reshape(shape) for n in names}
        results = {'all_strengths': {
            'images': len(images),
            'per_model': {n: {'predicted_grade_counts': distribution(grades[n]), 'share_grade_1_3_4': float(outcome[n].mean()),
                              'share_grade_2': float((grades[n] == GRADE).mean())} for n in names},
            'primary': compare(outcome, PRIMARY), 'secondary': compare(outcome, SECONDARY),
            'context': compare(outcome, CONTEXT)}}
        for k, step in enumerate(STRENGTHS):
            results[f'strength_{step / 1000:.2f}'] = {
                'images': SEEDS,
                'per_model': {n: {'predicted_grade_counts': distribution(grades[n][:, k]),
                                  'share_grade_1_3_4': float(outcome[n][:, k].mean()),
                                  'share_grade_2': float((grades[n][:, k] == GRADE).mean())} for n in names},
                'primary': compare(outcome, PRIMARY, [k]), 'secondary': compare(outcome, SECONDARY, [k]),
                'context': compare(outcome, CONTEXT, [k])}
        results['sources'] = {'images': len(sources), 'per_model': {
            n: {'predicted_grade_counts': distribution(pred['source'][n]),
                'share_grade_1_3_4': float(np.isin(pred['source'][n], TARGETS).mean()),
                'share_grade_2': float((pred['source'][n] == GRADE).mean())} for n in names}}
        verdict = results['all_strengths']['primary']['reading']

        # ---- outputs
        out.mkdir(parents=True, exist_ok=True)
        fields = ['image_id', 'set', 'strength', 'seed', 'source_id', 'file_sha256']
        for n in names:
            fields += [f'{n}_predicted'] + [f'{n}_p{g}' for g in range(5)]
        with open(out / 'predictions.csv', 'w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for s, items in (('synthetic', images), ('source', sources)):
                for k, item in enumerate(items):
                    row = {'image_id': item['id_code'], 'set': s,
                           'strength': f"{item['strength']:.2f}" if s == 'synthetic' else '',
                           'seed': item['seed'] if s == 'synthetic' else '',
                           'source_id': item['source_id'] if s == 'synthetic' else item['id_code'],
                           'file_sha256': item['png_sha256'] if s == 'synthetic' else project['processed'][item['id_code']]['output_sha256']}
                    for n in names:
                        row[f'{n}_predicted'] = int(pred[s][n][k])
                        row.update({f'{n}_p{g}': f'{probs[s][n][k][g]:.6f}' for g in range(5)})
                    writer.writerow(row)

        entries = []
        for step in STRENGTHS:
            for seed in range(FIRST_SEED, FIRST_SEED + SHEET_SEEDS):
                k = next(i for i, item in enumerate(images) if item['seed'] == seed and item['step'] == step)
                label = f'{step / 1000:.2f} #{seed} ' + ' '.join(f"{SHORT.get(n, n)} {pred['synthetic'][n][k]}" for n in names)
                entries.append((ff.prepare(images[k]['path'], True), label))
        ff.sheet(entries, out / 'sheet_shortcut.jpg')

        lines = [f'Shortcut check for Exp 2a | {len(images)} grade-{GRADE} img2img images of {check.name} (prepared '
                 f'like the Exp 2a synthetic training images) | outcome: predicted grade in {list(TARGETS)}',
                 f'Rule: primary {PRIMARY[0]} - {PRIMARY[1]}; 95% bootstrap over the {SEEDS} sources '
                 f'({RESAMPLES} resamples, default_rng({BOOTSTRAP_SEED})); lower bound > 0 = shortcut supported', '']
        for key, block in results.items():
            lines.append(f'{key} ({block["images"]} images)')
            for n in names:
                pm = block['per_model'][n]
                lines.append(f"  {n:9s} predicted grades 0-4 {pm['predicted_grade_counts']} | grade 1/3/4 "
                             f"{pm['share_grade_1_3_4']:.3f} | grade {GRADE} {pm['share_grade_2']:.3f}")
            for label in ('primary', 'secondary', 'context'):
                if label in block:
                    lines.append(f'  {label:9s} {fmt_cmp(block[label])}')
            lines.append('')
        lines.append(f'Result (primary rule): {verdict}')
        (out / 'shortcut_report.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')

        elapsed = time.perf_counter() - started
        summary = {
            'created_utc': datetime.now(timezone.utc).isoformat(), 'status': 'COMPLETE', 'version': 'shortcut_check_v2',
            'result': verdict, 'rule': {'outcome': f'predicted grade in {list(TARGETS)}', 'primary': list(PRIMARY),
                                        'secondary': list(SECONDARY), 'context': list(CONTEXT),
                                        'interval': f'95% percentile, paired bootstrap over the {SEEDS} sources '
                                                    f'(strengths of a source resampled together), {RESAMPLES} '
                                                    f'resamples, numpy default_rng({BOOTSTRAP_SEED})',
                                        'fixed': '18 Dec 2026, before any result'},
            'results': results,
            'check': {'folder': str(check), 'generate_summary_sha256': d.sha256(check / 'generate_summary.json'),
                      'generated_csv_sha256': d.sha256(check / 'generated.csv'), 'grade': GRADE,
                      'strengths': [s / 1000 for s in STRENGTHS], 'seeds': [FIRST_SEED, FIRST_SEED + SEEDS - 1],
                      'lora_runs': [r['run'] for r in generation.get('runs', []) if int(r['grade']) == GRADE]},
            'preparation': 'final_filter.prepare(path, masked=True): LANCZOS 512 -> 384, pixels farther than '
                           f'{ff.MASK_RADIUS} x 384 from the centre set to 0; then as a validation image',
            'models': {m['name']: {'run': m['run'], 'architecture': m['architecture'], 'extra_training_rows': m['extra_rows'],
                                   'epoch': m['best_epoch'], 'checkpoint': m['checkpoint'],
                                   'checkpoint_sha256': m['checkpoint_sha256'], 'validation_file': m['validation_file'],
                                   'validation_sha256': m['validation_sha256']} for m in models},
            'reproduction_check': reproduction,
            'device': device.type, 'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
            'map_workers': workers,
            'versions': {'python': platform.python_version(), 'torch': torch.__version__, 'numpy': np.__version__},
            'code_sha256': {Path(__file__).name: d.sha256(Path(__file__)),
                            'grade_check_classify.py': d.sha256(HERE / 'grade_check_classify.py'),
                            'final_filter.py': d.sha256(HERE / 'final_filter.py'),
                            'train_v2.py': d.sha256(HERE.parent / 'train_v2.py')},
            'outputs': {name: d.sha256(out / name) for name in ('predictions.csv', 'shortcut_report.txt', 'sheet_shortcut.jpg')},
            'elapsed_seconds': round(elapsed, 1)}
        (out / 'shortcut_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
        print('\n'.join(lines), flush=True)
        print(f'SHORTCUT CHECK DONE | {verdict} | {elapsed / 60:.1f} min | {out}', flush=True)
        return 0
    except Exception as exc:
        print(f'SHORTCUT CHECK STOPPED | {type(exc).__name__}: {exc}', flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
