r"""Why do generated images fail the border check? Corner statistics of the pools and of the real training images.

    ~/envs/cp2/bin/python ~/CP2/v2/synthesis/border_diag.py --pools <pool> [<pool> ...] --out <new folder>

The border check of final_filter.py counts a corner pixel as non-black when max(R, G, B) > 7 (the v1 crop threshold,
set for real photographs, whose background after preprocessing is padded with 0). Filter job of 11 Dec failed most
text-to-image images on it (grade 3: 3,886 of 3,900; grade 4: 1,831 of 1,950; grade 1 img2img: 22 of 1,300). This script
only measures; it changes nothing. For every image (synthetic: 512 -> 384 LANCZOS, as in the filter; real: the 384
training images) it records, over the corner pixels (farther than 0.52 x size from the centre):
  share_gt<T>   share of corner pixels with max(R, G, B) > T, for T = 7 (the rule), 15, 30, 60
  corner_p50 / corner_p90   median and 90th percentile of max(R, G, B) over the corner pixels
and the same share at 512 before resizing (does the resize matter?). For each T it applies the filter's form of the
rule (share_gt<T> <= 99th percentile of the real training images at the same T) and reports the pass rate per pool.

Outputs in --out: border_images.csv, border_summary.json, border_sheet.jpg (per pool 8 images that fail the rule
and per pool 4 that pass, plus 4 real training images with the highest share: the image, the same image with dark
values brightened x 8, and the corner pixels above 7 in red).
"""
import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np
from PIL import Image

import final_filter as ff

d, require = ff.d, ff.require
THRESHOLDS = (7, 15, 30, 60)


def measure(task):
    """(key, path, is_synthetic) -> dict of corner statistics."""
    key, path, synthetic = task
    with Image.open(path) as image:
        rgb = image.convert('RGB')
    stats = {}
    if synthetic:
        big = np.asarray(rgb).max(axis=2)
        stats['share_gt7_512'] = float((big > 7)[ff.corner_mask(big.shape[0])].mean())
        rgb = rgb.resize((d.SIZE, d.SIZE), Image.Resampling.LANCZOS)
    values = np.asarray(rgb).max(axis=2)[ff.corner_mask(d.SIZE)]
    for t in THRESHOLDS:
        stats[f'share_gt{t}'] = float((values > t).mean())
    stats['corner_p50'] = float(np.percentile(values, 50))
    stats['corner_p90'] = float(np.percentile(values, 90))
    return key, stats


def views(path, synthetic):
    """The image, a x8 brightened copy, and the corner pixels above 7 in red (384 x 384)."""
    with Image.open(path) as image:
        rgb = image.convert('RGB')
    if synthetic:
        rgb = rgb.resize((d.SIZE, d.SIZE), Image.Resampling.LANCZOS)
    a = np.asarray(rgb)
    bright = np.clip(a.astype(np.int32) * 8, 0, 255).astype(np.uint8)
    red = a.copy()
    red[(a.max(axis=2) > ff.BLACK) & ff.corner_mask(d.SIZE)] = (255, 0, 0)
    return [Image.fromarray(a), Image.fromarray(bright), Image.fromarray(red)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pools', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=ff.gc.PROJECT_ROOT)
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    started = time.perf_counter()
    try:
        root = args.root.resolve()
        out = args.out if args.out.is_absolute() else root / args.out
        out.mkdir(parents=True, exist_ok=False)
        tasks, meta = [], {}
        project = d.load_project(root)
        for r in project['rows']['train']:
            key = ('real', r['id_code'])
            meta[key] = {'source': 'real', 'grade': int(r['diagnosis']), 'seed': ''}
            tasks.append((key, root / 'processed_images_384_v1' / f"{r['id_code']}.png", False))
        for pool in args.pools:
            pool = pool if pool.is_absolute() else root / pool
            require((pool / 'generated.csv').is_file(), f'{pool}: no generated.csv')
            with open(pool / 'generated.csv', encoding='utf-8', newline='') as stream:
                for r in csv.DictReader(stream):
                    key = (pool.name, r['seed'])
                    meta[key] = {'source': pool.name, 'grade': int(r['grade']), 'seed': r['seed'], 'path': pool / r['file']}
                    tasks.append((key, pool / r['file'], True))
        print(f'Border diagnosis | {sum(m["source"] == "real" for m in meta.values())} real training images | '
              f'{len(args.pools)} pools, {len(tasks) - sum(m["source"] == "real" for m in meta.values())} generated images | '
              f'{args.workers} workers', flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool_exec:
            for key, stats in pool_exec.map(measure, tasks, chunksize=32):
                meta[key].update(stats)

        sources = ['real'] + [p.name for p in args.pools]
        real = [m for m in meta.values() if m['source'] == 'real']
        limits = {t: float(np.percentile([m[f'share_gt{t}'] for m in real], ff.BORDER_PERCENTILE)) for t in THRESHOLDS}
        summary = {'created_utc': datetime.now(timezone.utc).isoformat(), 'status': 'DONE', 'thresholds': list(THRESHOLDS),
                   'real_p99_limits': {str(t): v for t, v in limits.items()}, 'sources': {}}
        print('Limits (99th percentile of the real training images): '
              + ', '.join(f'>{t}: {v:.4f}' for t, v in limits.items()))
        print('source                              images | median share >7  >15  >30  >60 | corner p50 p90 (median) | '
              'pass at >7  >15  >30  >60 | share >7 at 512')
        for s in sources:
            rows = [m for m in meta.values() if m['source'] == s]
            med = {t: float(np.median([m[f'share_gt{t}'] for m in rows])) for t in THRESHOLDS}
            passed = {t: float(np.mean([m[f'share_gt{t}'] <= limits[t] for m in rows])) for t in THRESHOLDS}
            p50 = float(np.median([m['corner_p50'] for m in rows]))
            p90 = float(np.median([m['corner_p90'] for m in rows]))
            at512 = float(np.median([m['share_gt7_512'] for m in rows])) if s != 'real' else None
            summary['sources'][s] = {'images': len(rows), 'median_share': med, 'pass_rate': passed,
                                     'median_corner_p50': p50, 'median_corner_p90': p90, 'median_share_gt7_512': at512}
            print(f'{s:<36}{len(rows):>6} | ' + ' '.join(f'{med[t]:.3f}' for t in THRESHOLDS) + f' | {p50:5.1f} {p90:5.1f}'
                  f'        | ' + ' '.join(f'{passed[t]:.3f}' for t in THRESHOLDS)
                  + (f' | {at512:.3f}' if at512 is not None else ' |   -'), flush=True)

        fields = ['source', 'grade', 'seed', 'key'] + [f'share_gt{t}' for t in THRESHOLDS] + ['corner_p50', 'corner_p90', 'share_gt7_512']
        with open(out / 'border_images.csv', 'w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            for (src, k), m in meta.items():
                writer.writerow({**m, 'key': k, 'share_gt7_512': m.get('share_gt7_512', '')})

        rng = np.random.default_rng(42)
        entries = []
        for s in sources[1:]:
            rows = [m for m in meta.values() if m['source'] == s]
            fail = [m for m in rows if m['share_gt7'] > limits[7]]
            ok = [m for m in rows if m['share_gt7'] <= limits[7]]
            for group, n, tag in ((fail, 8, 'fail'), (ok, 4, 'pass')):
                for i in rng.permutation(len(group))[:n]:
                    m = group[int(i)]
                    label = f'{s[:18]} s{m["seed"]} {tag} {m["share_gt7"]:.2f}'
                    for v, suffix in zip(views(m['path'], True), ('', ' x8', ' red')):
                        entries.append((v, label + suffix if suffix else label))
        top_real = sorted(((k, m) for k, m in meta.items() if m['source'] == 'real'), key=lambda x: -x[1]['share_gt7'])[:4]
        for (src, k), m in top_real:
            path = root / 'processed_images_384_v1' / f'{k}.png'
            for v, suffix in zip(views(path, False), ('', ' x8', ' red')):
                entries.append((v, f'real {k[:8]} {m["share_gt7"]:.2f}{suffix}'))
        ff.sheet(entries, out / 'border_sheet.jpg', columns=6)
        summary['seconds'] = round(time.perf_counter() - started, 1)
        summary['code_sha256'] = {Path(__file__).name: d.sha256(Path(__file__))}
        (out / 'border_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print(f'BORDER DIAGNOSIS DONE | {out} | {summary["seconds"] / 60:.1f} min', flush=True)
        return 0
    except Exception as exc:
        print(f'BORDER DIAGNOSIS STOPPED | {type(exc).__name__}: {exc}', flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
