r"""Exp 2 synthetic training images: filter the generated pools and write the training manifests.

    ~/envs/cp2/bin/python ~/CP2/v2/synthesis/final_filter.py --pools <pool folder> [...] --classifier-runs <run> [...] \
        --manifest 2a:3=124,4=190 --manifest 2b:3=522,4=456 --out environment/synthesis_v2/final/<name>

A pool is a folder written by grade_check_generate.py (one grade, one checkpoint, many seeds). Every pool image
passes three checks, fixed on 11 Dec 2026 before any pool was generated:

  grade   the ensemble of the Exp 1 classifiers (mean softmax, as in the grade check) predicts the LoRA's grade
          (per-image filter, as in Zhang et al., 2025; it keeps images the classifiers already recognise);
  copy    the cosine similarity to the nearest training image of the grade (ImageNet DenseNet121 features, from the
          pool's generated.csv) is not above the median real-real nearest-neighbour similarity of that grade: a kept
          image is no closer to a training image than a typical training image is to its own nearest neighbour;
  border  the share of non-black pixels (max(R, G, B) > 7, the v1 crop threshold) in the corners outside the
          inscribed circle of the 384 x 384 image is not above the 99th percentile of the same share over the
          2,453 real training images: no synthetic image has a background that real images do not have.

Kept images are taken per grade in seed order (pools in the order given), so every manifest is reproducible and a
smaller manifest is the first part of a larger one. The images used are resized 512 -> 384 with Pillow LANCZOS (the
same resize as in the grading) and written once to <out>/images/. Outputs in --out: images/, manifest_<name>.csv
(the columns train_v2.py needs plus the check values), pool_decisions.csv (every pool image with its checks),
sheet_kept.jpg (16 random kept images per grade, seed 42) and sheet_rejected.jpg (up to 8 per grade and reason),
final_summary.json. A run that stops for too few kept images still writes pool_decisions.csv and
sheet_rejected.jpg. No validation, test or IDRiD image is used for any decision (validation images are read only by
the reproduction check of the classifiers).

--mask-background (added 11 Dec 2026, after the first filter run, which stopped because 3,886 of 3,900 grade-3 and
1,831 of 1,950 grade-4 text-to-image images failed the border check; border_diag.py, job 9476: their corners hold
image content, median corner max(R, G, B) about 100, not dark grey, while real and img2img corners are black). This is
a change to the rules fixed before generation, made after seeing the pools, and is reported as such. With the option,
every pool image (all grades, also the img2img images) is prepared as: resize 512 -> 384 with LANCZOS, then every pixel
farther than 0.5 x 384 from the centre (outside the inscribed circle) is set to 0, as the v1 preprocessing pads the
real images with 0 around the fundus (median real corner share 0.0002). The prepared image is what is graded, checked
and written. The checks then are:
  grade   as above, on the prepared image;
  copy    as above, but the cosine is recomputed on the prepared image (the black corners make an image more like the
          real ones), against the 512 training images of the grade, with the same threshold;
  border  as above (it is 0 after the mask; kept as a sanity check);
  rim     a coloured or white ring just inside the circle would survive the mask: the share of pixels in the ring
          0.46-0.50 x 384 from the centre that are bright (max > 30; the dark edge of real photos is not counted) and
          not red-dominant (max(G, B) >= R, as a white, blue or green ring is and the retina is not) is not above
          the 99th percentile of the same share over the 2,453 real training images.

--exclude <csv> (added 12 Dec 2026): images listed by id_code (columns id_code, reason) are removed with the reason
"visual", whatever the other checks say; the next kept images take their places. For the visual review of the kept
images (review_sheets.py), with the criterion fixed before the review: two or more optic discs in one image
(anatomically impossible). Every listed id_code must be an image of the given pools.
"""
import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import grade_check_classify as gc

t2, t1, d, require = gc.t2, gc.t1, gc.d, gc.require
BLACK = 7                      # v1 crop threshold on max(R, G, B)
CORNER_RADIUS = 0.52           # corners = farther than 0.52 x size from the centre (outside the inscribed circle)
BORDER_PERCENTILE = 99
MASK_RADIUS = 0.5              # --mask-background: pixels farther than 0.5 x size from the centre are set to 0
RIM_INNER = 0.46               # rim check: the ring between 0.46 and 0.5 x size from the centre
RIM_BRIGHT = 30                # rim check counts pixels with max(R, G, B) > 30 (ignores the dark edge of real fundus photos)
MANIFEST_COLUMNS = ['id_code', 'diagnosis', 'split', 'source', 'output_path', 'output_sha256', 'pool', 'lora_run',
                    'checkpoint', 'seed', 'guidance_scale', 'pool_png_sha256', 'ensemble_probability',
                    'max_cosine', 'copy_threshold', 'corner_nonblack_share', 'border_threshold', 'background_mask',
                    'max_cosine_generation', 'rim_share', 'rim_threshold']


def corner_mask(size):
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2
    return np.hypot(yy - c, xx - c) > CORNER_RADIUS * size


def corner_share(array, mask):
    return float((array.max(axis=2) > BLACK)[mask].mean())


def distance_from_centre(size):
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2
    return np.hypot(yy - c, xx - c)


def background_mask(size):
    return distance_from_centre(size) > MASK_RADIUS * size


def rim_mask(size):
    r = distance_from_centre(size)
    return (r > RIM_INNER * size) & (r <= MASK_RADIUS * size)


def rim_share(array, mask):
    """Share of ring pixels that are bright (max > 30) and not red-dominant (max(G, B) >= R)."""
    px = array[mask].astype(np.int32)
    return float(((px.max(axis=1) > RIM_BRIGHT) & (np.maximum(px[:, 1], px[:, 2]) >= px[:, 0])).mean())


def prepare(path, masked):
    """The 384 x 384 image that is graded, checked and written: LANCZOS resize, then (masked) the background set to 0."""
    with Image.open(path) as source:
        image = source.convert('RGB')
    if image.size != (d.SIZE, d.SIZE):
        image = image.resize((d.SIZE, d.SIZE), Image.Resampling.LANCZOS)
    if masked:
        array = np.asarray(image).copy()
        array[background_mask(d.SIZE)] = 0
        image = Image.fromarray(array)
    return image


def write_decisions(out, pool_rows, used):
    fields = ['id_code', 'grade', 'step', 'seed', 'pool', 'predicted', 'ensemble_probability', 'max_cosine',
              'max_cosine_generation', 'copy_threshold', 'corner_nonblack_share', 'border_threshold', 'rim_share',
              'rim_threshold', 'kept', 'reasons', 'used']
    with open(out / 'pool_decisions.csv', 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for r in pool_rows:
            writer.writerow({k: r[k] for k in fields if k != 'used'} | {'used': r['id_code'] in used})


def rejected_sheet(out, pool_rows, masked):
    """Up to 8 images per grade and reason (border, copy, rim), as prepared for grading."""
    entries = []
    for g in sorted({r['grade'] for r in pool_rows}):
        for reason in ('border', 'copy', 'rim', 'visual'):
            rows = [r for r in pool_rows if r['grade'] == g and reason in r['reasons'].split('+')][:8]
            entries += [(prepare(r['path'], masked), f"{reason} g{g} seed {r['seed']} "
                         f"{r['rim_share'] if reason == 'rim' else r['corner_nonblack_share']:.2f}") for r in rows]
    sheet(entries, out / 'sheet_rejected.jpg')


class PreparedFiles(gc.ImageFiles):
    """The grading dataset, reading each pool image as prepare() makes it."""

    def __init__(self, rows, masked):
        super().__init__(rows)
        self.masked = masked

    def read_image(self, image_id):
        return prepare(self.paths[image_id], self.masked)


def parse_manifest(text):
    name, spec = text.split(':', 1)
    require(name and name.replace('_', '').isalnum(), f'Manifest name must be letters, digits or _: {name}')
    counts = {}
    for part in spec.split(','):
        grade, count = part.split('=')
        counts[int(grade)] = int(count)
    require(all(g in (1, 2, 3, 4) and n > 0 for g, n in counts.items()), f'Invalid manifest counts: {text}')
    return name, counts


def font(size=14):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def sheet(entries, path, columns=8, tile=192):
    """entries: list of (PIL image, label). Rows of `columns` tiles."""
    if not entries:
        return
    rows = (len(entries) + columns - 1) // columns
    canvas = Image.new('RGB', (columns * tile, rows * (tile + 20)), 'white')
    draw = ImageDraw.Draw(canvas)
    for k, (image, label) in enumerate(entries):
        x, y = (k % columns) * tile, (k // columns) * (tile + 20)
        canvas.paste(image.convert('RGB').resize((tile, tile), Image.Resampling.LANCZOS), (x, y + 20))
        draw.text((x + 3, y + 3), label, fill='black', font=font())
    canvas.save(path, quality=90)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pools', type=Path, nargs='+', required=True, help='pool folders (grade_check_generate.py output)')
    parser.add_argument('--classifier-runs', type=Path, nargs='+', required=True, help='Exp 1 run folders (A0-A3)')
    parser.add_argument('--manifest', action='append', required=True, help='name:grade=count,grade=count (e.g. 2a:3=124,4=190)')
    parser.add_argument('--out', type=Path, required=True, help='new folder inside environment/synthesis_v2')
    parser.add_argument('--root', type=Path, default=gc.PROJECT_ROOT)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--map-workers', type=int, default=None)
    parser.add_argument('--mask-background', action='store_true', help='set the background outside the inscribed circle '
                        'to 0 and add the rim check (see above)')
    parser.add_argument('--exclude', type=Path, default=None, help='CSV (id_code, reason) of images removed after the '
                        'visual review (see above)')
    args = parser.parse_args()
    masked = args.mask_background
    started = time.perf_counter()
    try:
        root = args.root.resolve()
        out = (args.out if args.out.is_absolute() else root / args.out).resolve()
        require((root / 'environment/synthesis_v2').resolve() in out.parents, 'The output folder must be inside environment/synthesis_v2.')
        require(not out.exists() or not any(out.iterdir()), f'{out} is not empty; use a new folder.')
        manifests = [parse_manifest(m) for m in args.manifest]
        require(len({n for n, _ in manifests}) == len(manifests), 'Manifest names must be unique.')
        device = torch.device('cuda' if args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available()) else 'cpu')
        require(device.type == 'cpu' or torch.cuda.is_available(), 'CUDA unavailable.')
        workers = t2.default_workers() if args.map_workers is None else args.map_workers
        torch.set_num_threads(min(4, torch.get_num_threads()))
        t1.seed_runtime(42)

        # ---- pools
        pool_rows, pool_info = [], []
        for order, pool in enumerate(args.pools):
            pool = (pool if pool.is_absolute() else root / pool).resolve()
            summary = json.loads((pool / 'generate_summary.json').read_text(encoding='utf-8'))
            require(summary.get('status') == 'COMPLETE' and len(summary['runs']) == 1 and len(summary['steps']) == 1,
                    f'{pool.name}: expected a complete pool with one LoRA run and one checkpoint.')
            run = summary['runs'][0]
            grade, step = int(run['grade']), int(summary['steps'][0])
            copy_threshold = float(run['real_real_nearest_reference']['p50'])
            with open(pool / 'generated.csv', encoding='utf-8', newline='') as stream:
                rows = list(csv.DictReader(stream))
            for r in rows:
                path = pool / r['file']
                require(path.is_file() and d.sha256(path) == r['png_sha256'], f'{path}: missing or changed.')
                pool_rows.append({'id_code': f"syn_g{grade}_s{step:05d}_{int(r['seed']):06d}", 'diagnosis': str(grade),
                                  'grade': grade, 'step': step, 'seed': int(r['seed']), 'path': path, 'pool': pool.name, 'order': order,
                                  'lora_run': Path(run['run']).name, 'guidance_scale': summary['guidance_scale'],
                                  'pool_png_sha256': r['png_sha256'], 'max_cosine': float(r['max_cosine']),
                                  'copy_threshold': copy_threshold, 'run_dir': run['run']})
            pool_info.append({'pool': str(pool), 'grade': grade, 'step': step, 'images': len(rows),
                              'lora_run': run['run'], 'guidance_scale': summary['guidance_scale'],
                              'seeds': summary['seeds'], 'copy_threshold_real_real_median': copy_threshold})
            print(f'Pool {pool.name}: grade {grade}, checkpoint {step}, {len(rows)} images, seeds {summary["seeds"]}, '
                  f'guidance {summary["guidance_scale"]}, copy threshold {copy_threshold:.4f}', flush=True)
        ids = [r['id_code'] for r in pool_rows]
        require(len(set(ids)) == len(ids), 'Two pools contain the same grade, checkpoint and seed.')
        needed = {}
        for _, counts in manifests:
            for g, n in counts.items():
                needed[g] = max(needed.get(g, 0), n)
        require(set(needed) <= {r['grade'] for r in pool_rows}, f'No pool for grade(s) {sorted(set(needed) - {r["grade"] for r in pool_rows})}.')

        # ---- visual exclusions
        excluded, exclusion_record = {}, None
        if args.exclude is not None:
            path = args.exclude if args.exclude.is_absolute() else root / args.exclude
            with open(path, encoding='utf-8', newline='') as stream:
                for r in csv.DictReader(stream):
                    require(r['id_code'] not in excluded, f'{r["id_code"]} is listed twice in {path.name}.')
                    excluded[r['id_code']] = r.get('reason', '')
            known = {r['id_code'] for r in pool_rows}
            unknown = sorted(set(excluded) - known)
            require(not unknown, f'{len(unknown)} listed images are not in the pools, e.g. {unknown[:3]}.')
            exclusion_record = {'file': str(path), 'sha256': d.sha256(path), 'images': len(excluded)}
            print(f'Visual exclusions: {len(excluded)} images listed in {path.name} '
                  + ', '.join(f'grade {g}: {sum(r["id_code"] in excluded for r in pool_rows if r["grade"] == g)}'
                              for g in sorted({r['grade'] for r in pool_rows})), flush=True)

        # ---- copy check on the prepared images (--mask-background only); fails early if the feature weights are missing
        for r in pool_rows:
            r['max_cosine_generation'] = r['max_cosine']
        if masked:
            import grade_check_generate as gg
            import preview_lora as pl
            extractor = pl.feature_model(device)
            for run_dir in sorted({r['run_dir'] for r in pool_rows}):
                settings = json.loads((Path(run_dir) / 'run_settings.json').read_text(encoding='utf-8'))
                train_ids, train_feats = gg.training_features(extractor, settings, device)
                rows = [r for r in pool_rows if r['run_dir'] == run_dir]
                for start in range(0, len(rows), 64):
                    chunk = rows[start:start + 64]
                    sims = pl.features(extractor, [prepare(r['path'], True) for r in chunk], device) @ train_feats.T
                    for r, value in zip(chunk, sims.max(dim=1).values.tolist()):
                        r['max_cosine'] = round(float(value), 6)
                values = np.array([r['max_cosine'] for r in rows])
                before = np.array([r['max_cosine_generation'] for r in rows])
                print(f'Copy check on the masked images, {Path(run_dir).name}: max cosine mean {values.mean():.4f}, max '
                      f'{values.max():.4f} (at generation: mean {before.mean():.4f}, max {before.max():.4f}); threshold '
                      f'{rows[0]["copy_threshold"]:.4f}', flush=True)
            del extractor

        # ---- border (and rim) thresholds from the real training images
        project = d.load_project(root)
        mask, ring = corner_mask(d.SIZE), rim_mask(d.SIZE)
        real_shares, real_rims = [], []
        for r in project['rows']['train']:
            with Image.open(root / 'processed_images_384_v1' / f"{r['id_code']}.png") as image:
                array = np.asarray(image.convert('RGB'))
            real_shares.append(corner_share(array, mask))
            real_rims.append(rim_share(array, ring))
        real_shares, real_rims = np.array(real_shares), np.array(real_rims)
        border_threshold = float(np.percentile(real_shares, BORDER_PERCENTILE))
        rim_threshold = float(np.percentile(real_rims, BORDER_PERCENTILE))
        print(f'Border check: corner non-black share of {len(real_shares)} real training images: median '
              f'{np.median(real_shares):.4f}, {BORDER_PERCENTILE}th percentile {border_threshold:.4f} (threshold)', flush=True)
        if masked:
            print(f'Background mask: outside {MASK_RADIUS} x {d.SIZE} px set to 0. Rim check: bright (> {RIM_BRIGHT}), not red-dominant '
                  f'share of the ring {RIM_INNER}-{MASK_RADIUS} x size in the real training images: median '
                  f'{np.median(real_rims):.4f}, {BORDER_PERCENTILE}th percentile {rim_threshold:.4f} (threshold)', flush=True)

        # ---- grading
        models = [gc.load_classifier(run, device) for run in args.classifier_runs]
        variants = [m['variant'] for m in models]
        require(len(set(variants)) == len(variants), f'One run per variant; got {variants}.')
        reproduction = gc.reproduction_check(models, root, workers, device)
        print('Reproduction check: logits equal the saved validation logits | max difference '
              + ', '.join(f'{v} {x:.1e}' for v, x in reproduction['max_abs_logit_difference'].items()), flush=True)
        logits = gc.logits_for(models, PreparedFiles(pool_rows, masked), workers, device)
        probs = np.mean([torch.softmax(torch.from_numpy(logits[v]), -1).numpy() for v in variants], axis=0)

        # ---- checks
        for k, r in enumerate(pool_rows):
            small = prepare(r['path'], masked)
            r['predicted'] = int(probs[k].argmax())
            r['ensemble_probability'] = float(probs[k][r['grade']])
            r['corner_nonblack_share'] = corner_share(np.asarray(small), mask)
            r['border_threshold'] = border_threshold
            r['rim_share'] = rim_share(np.asarray(small), ring)
            r['rim_threshold'] = rim_threshold
            reasons = []
            if r['predicted'] != r['grade']:
                reasons.append('grade')
            if r['max_cosine'] > r['copy_threshold']:
                reasons.append('copy')
            if r['corner_nonblack_share'] > border_threshold:
                reasons.append('border')
            if masked and r['rim_share'] > rim_threshold:
                reasons.append('rim')
            if r['id_code'] in excluded:
                reasons.append('visual')
            r['kept'] = not reasons
            r['reasons'] = '+'.join(reasons)

        kept = {}
        for r in sorted(pool_rows, key=lambda r: (r['order'], r['seed'])):
            if r['kept']:
                kept.setdefault(r['grade'], []).append(r)
        counts_table = {}
        for g in sorted({r['grade'] for r in pool_rows}):
            rows = [r for r in pool_rows if r['grade'] == g]
            counts_table[str(g)] = {
                'generated': len(rows), 'kept': len(kept.get(g, [])),
                'failed_grade': sum('grade' in r['reasons'] for r in rows),
                'failed_copy': sum('copy' in r['reasons'] for r in rows),
                'failed_border': sum('border' in r['reasons'] for r in rows),
                'failed_rim': sum('rim' in r['reasons'] for r in rows),
                'failed_visual': sum('visual' in r['reasons'] for r in rows),
                'predicted_counts': np.bincount([r['predicted'] for r in rows], minlength=5).tolist()}
            c = counts_table[str(g)]
            print(f"Grade {g}: {c['generated']} generated | predicted 0-4 {c['predicted_counts']} | failed grade "
                  f"{c['failed_grade']}, copy {c['failed_copy']}, border {c['failed_border']}"
                  + (f", rim {c['failed_rim']}" if masked else '') + (f", visual {c['failed_visual']}" if excluded else '')
                  + f" | kept {c['kept']} "
                  f"({c['kept'] / max(1, c['generated']):.1%})", flush=True)
        short = {g: (n, len(kept.get(g, []))) for g, n in needed.items() if len(kept.get(g, [])) < n}
        if short:   # keep the per-image decisions and the rejected sheet, so a stopped run can still be inspected
            out.mkdir(parents=True, exist_ok=True)
            write_decisions(out, pool_rows, set())
            rejected_sheet(out, pool_rows, masked)
        require(not short, 'Not enough kept images: ' + ', '.join(f'grade {g} needs {n}, has {h}' for g, (n, h) in short.items())
                + '. Generate a larger pool (another first seed) and pass both pools.')

        # ---- write images and manifests
        out.mkdir(parents=True, exist_ok=True)
        (out / 'images').mkdir()
        used = {}
        for g, n in needed.items():
            for r in kept[g][:n]:
                path = out / 'images' / f"{r['id_code']}.png"
                prepare(r['path'], masked).save(path)
                r['output_path'] = path.relative_to(root).as_posix()
                r['output_sha256'] = d.sha256(path)
                used[r['id_code']] = r
        digests = [r['output_sha256'] for r in used.values()]
        real_digests = {v['output_sha256'] for v in project['processed'].values()}
        require(len(set(digests)) == len(digests), 'Two synthetic images are the same file.')
        require(not set(digests) & real_digests, 'A synthetic image is the same file as a real processed image.')
        manifest_files = {}
        for name, counts in manifests:
            path = out / f'manifest_{name}.csv'
            with open(path, 'w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=MANIFEST_COLUMNS)
                writer.writeheader()
                for g in sorted(counts):
                    for r in kept[g][:counts[g]]:
                        writer.writerow({'id_code': r['id_code'], 'diagnosis': g, 'split': 'train', 'source': 'synthetic',
                                         'output_path': r['output_path'], 'output_sha256': r['output_sha256'],
                                         'pool': r['pool'], 'lora_run': r['lora_run'], 'checkpoint': r['step'],
                                         'seed': r['seed'], 'guidance_scale': r['guidance_scale'],
                                         'pool_png_sha256': r['pool_png_sha256'],
                                         'ensemble_probability': f"{r['ensemble_probability']:.6f}",
                                         'max_cosine': r['max_cosine'], 'copy_threshold': f"{r['copy_threshold']:.6f}",
                                         'corner_nonblack_share': f"{r['corner_nonblack_share']:.6f}",
                                         'border_threshold': f"{border_threshold:.6f}",
                                         'background_mask': 'outside_0.5' if masked else 'none',
                                         'max_cosine_generation': r['max_cosine_generation'],
                                         'rim_share': f"{r['rim_share']:.6f}", 'rim_threshold': f"{rim_threshold:.6f}"})
            manifest_files[name] = {'file': path.relative_to(root).as_posix(), 'sha256': d.sha256(path),
                                    'counts': {str(g): n for g, n in sorted(counts.items())}}
            print(f"Manifest {name}: {sum(counts.values())} images ({', '.join(f'grade {g}: {n}' for g, n in sorted(counts.items()))}) "
                  f"-> {manifest_files[name]['file']}", flush=True)
        write_decisions(out, pool_rows, set(used))

        # ---- contact sheets
        rng = np.random.default_rng(42)
        entries = []
        for g in sorted(kept):
            pick = rng.choice(len(kept[g]), size=min(16, len(kept[g])), replace=False)
            for k in sorted(pick):
                r = kept[g][k]
                entries.append((prepare(r['path'], masked), f"kept g{g} seed {r['seed']} p{g} {r['ensemble_probability']:.2f}"))
        sheet(entries, out / 'sheet_kept.jpg')
        rejected_sheet(out, pool_rows, masked)

        seconds = time.perf_counter() - started
        summary = {'status': 'DONE', 'created_utc': datetime.now(timezone.utc).isoformat(),
                   'rules': {'grade': 'ensemble prediction equals the LoRA grade',
                             'copy': 'max cosine to the grade training images <= real-real nearest-neighbour median',
                             'border': f'corner non-black share (max RGB > {BLACK}, outside {CORNER_RADIUS} x size) <= '
                                       f'{BORDER_PERCENTILE}th percentile of the real training images',
                             'order': 'per grade, pools in the given order, then seed', 'fixed': '11 Dec 2026, before generation',
                             'background_mask': (f'outside {MASK_RADIUS} x size set to 0 before grading and checks; copy '
                                                 f'recomputed on the masked image; rim: bright (> {RIM_BRIGHT}), not red-dominant share of '
                                                 f'the ring {RIM_INNER}-{MASK_RADIUS} x size <= {BORDER_PERCENTILE}th percentile '
                                                 f'of the real training images (added 11 Dec 2026 after the first filter run)')
                                                if masked else 'none'},
                   'rim_threshold': rim_threshold, 'visual_exclusions': exclusion_record,
                   'real_rim_share': {'median': float(np.median(real_rims)), 'p99': rim_threshold, 'max': float(real_rims.max())},
                   'border_threshold': border_threshold,
                   'real_corner_share': {'images': int(len(real_shares)), 'median': float(np.median(real_shares)),
                                         'p99': border_threshold, 'max': float(real_shares.max())},
                   'pools': pool_info, 'counts': counts_table, 'manifests': manifest_files, 'images_written': len(used),
                   'reproduction_check': reproduction,
                   'classifiers': [{k: m[k] for k in ('variant', 'run', 'best_epoch', 'checkpoint_sha256', 'boundary_weight')}
                                   for m in models],
                   'device': device.type, 'map_workers': workers, 'seconds': round(seconds, 1)}
        (out / 'final_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print(f'FINAL FILTER DONE | {len(used)} images written in {seconds / 60:.1f} min | {out}', flush=True)
        return 0
    except Exception as exc:
        print(f'FINAL FILTER STOPPED | {type(exc).__name__}: {exc}', flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
