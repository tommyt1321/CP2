r"""Diagnosis, part 2: grade the resampled and the autoencoded validation images with the Exp 1 classifiers.

    ~/envs/cp2/bin/python ~/CP2/v2/synthesis/vae_check_grade.py --folder <folder of vae_check.py> --classifier-runs <run> [<run> ...]

Both versions of every validation image (resampled = 384 -> 512; vae = the same image encoded and decoded by the
Stable Diffusion 1.5 autoencoder) are resized back to 384 with Pillow LANCZOS and graded exactly like the synthetic
images in grade_check_classify.py (same classifiers, kept checkpoints, preparation, worker processes, ensemble =
mean of the classifiers' probabilities), after the same reproduction check on the saved validation logits. The
saved validation predictions of the original 384 images are shown for reference (no rerun).

Per grade, ensemble: recall of the original, resampled and vae versions; loss = recall(resampled) - recall(vae)
with a paired bootstrap 95% interval (10,000 resamples of the grade's images, seed 42; percentile interval) and
McNemar's exact test on the paired correct/incorrect results (two-sided).
Reading, fixed before the run (11 Dec 2026): a grade "LOSES" its signs in the autoencoder if recall(vae) is lower
than recall(resampled) with McNemar p < 0.05; otherwise "no significant loss", reported with the interval, which
is wide for the small grades (27 images of grade 3, 41 of grade 4, 51 of grade 1).

Outputs in the folder: vae_predictions.csv (one row per image, version and grader), vae_grade_summary.json.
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

import grade_check_classify as gc

t2, t1, d, require = gc.t2, gc.t1, gc.d, gc.require
VERSIONS = ('resampled', 'vae')
RESAMPLES, SEED = 10_000, 42


def paired_interval(a, b, rng):
    """Percentile 95% interval of mean(a) - mean(b) over paired bootstrap resamples."""
    n = len(a)
    idx = rng.integers(0, n, size=(RESAMPLES, n))
    diffs = a[idx].mean(1) - b[idx].mean(1)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--folder', type=Path, required=True, help='folder written by vae_check.py')
    parser.add_argument('--classifier-runs', type=Path, nargs='+', required=True, help='Exp 1 run folders (A0-A3)')
    parser.add_argument('--root', type=Path, default=gc.PROJECT_ROOT, help='project root (default: folder above v2/)')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--map-workers', type=int, default=None, help='worker processes (default: CPUs - 1, at most 8)')
    args = parser.parse_args()
    started = time.perf_counter()
    try:
        folder = args.folder.resolve()
        require((folder / 'vae_images.csv').is_file() and (folder / 'vae_summary.json').is_file(),
                f'{folder}: run vae_check.py first.')
        require(not (folder / 'vae_grade_summary.json').exists(), f'{folder} is already graded.')
        require(args.device != 'cuda' or torch.cuda.is_available(), 'CUDA unavailable.')
        device = torch.device('cuda' if args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available()) else 'cpu')
        workers = t2.default_workers() if args.map_workers is None else args.map_workers
        torch.set_num_threads(min(4, torch.get_num_threads()))
        t1.seed_runtime(42)
        root = args.root.resolve()
        with open(folder / 'vae_images.csv', encoding='utf-8', newline='') as stream:
            images = list(csv.DictReader(stream))
        project = d.load_project(root)
        validation = {r['id_code']: r for r in project['rows']['validation']}
        for r in images:
            require(r['id_code'] in validation and int(validation[r['id_code']]['diagnosis']) == int(r['diagnosis']),
                    f"{r['id_code']}: not a validation image of grade {r['diagnosis']}.")
            require(project['processed'][r['id_code']]['output_sha256'] == r['source_sha256'],
                    f"{r['id_code']}: the source image differs from the preprocessing manifest.")
            for version in VERSIONS:
                path = folder / r[f'{version}_file']
                require(path.is_file() and d.sha256(path) == r[f'{version}_sha256'], f'{path}: missing or changed.')

        models = [gc.load_classifier(run, device) for run in args.classifier_runs]
        variants = [m['variant'] for m in models]
        require(len(set(variants)) == len(variants), f'One run per variant; got {variants}.')
        print(f'Autoencoder check grading | {len(images)} validation images x 2 versions | classifiers '
              f'{", ".join(variants)} + ensemble | device {device.type} | worker processes: {workers}', flush=True)
        t0 = time.perf_counter()
        reproduction = gc.reproduction_check(models, root, workers, device)
        print('Reproduction check (first 4 validation images): logits equal the saved validation logits | max difference '
              + ', '.join(f'{v} {x:.1e}' for v, x in reproduction['max_abs_logit_difference'].items())
              + f' | {time.perf_counter() - t0:.0f} s', flush=True)

        labels = np.array([int(r['diagnosis']) for r in images])
        probabilities = {}
        for version in VERSIONS:
            rows = [{'id_code': r['id_code'], 'diagnosis': r['diagnosis'], 'path': folder / r[f'{version}_file']} for r in images]
            logits = gc.logits_for(models, gc.ImageFiles(rows), workers, device)
            probs = {v: torch.softmax(torch.from_numpy(logits[v]), -1).numpy() for v in variants}
            probs['ensemble'] = np.mean([probs[v] for v in variants], axis=0)
            probabilities[version] = probs
        saved = {}
        for m in models:
            where = {str(i): k for k, i in enumerate(m['validation']['id_codes'])}
            saved[m['variant']] = np.stack([m['validation']['probabilities'][where[r['id_code']]] for r in images])
        saved['ensemble'] = np.mean([saved[v] for v in variants], axis=0)
        probabilities['original'] = saved
        graders = variants + ['ensemble']

        rng = np.random.default_rng(SEED)
        results = {}
        for grader in graders:
            pred = {v: probabilities[v][grader].argmax(1) for v in ('original',) + VERSIONS}
            cm = {v: np.zeros((5, 5), dtype=np.int64) for v in pred}
            for v in pred:
                np.add.at(cm[v], (labels, pred[v]), 1)
            overall = {v: t1.metrics_from_confusion(cm[v]) for v in pred}
            grades = {}
            for g in range(5):
                mask = labels == g
                if not mask.any():
                    continue
                ok = {v: (pred[v][mask] == g).astype(float) for v in pred}
                b = int(((ok['resampled'] == 1) & (ok['vae'] == 0)).sum())
                c = int(((ok['resampled'] == 0) & (ok['vae'] == 1)).sum())
                entry = {'images': int(mask.sum()), **{f'recall_{v}': float(ok[v].mean()) for v in pred},
                         'loss': float(ok['resampled'].mean() - ok['vae'].mean()),
                         'mcnemar_lost_gained': [b, c], 'mcnemar_p': gc.mcnemar_exact(b, c),
                         'predicted_counts_vae': np.bincount(pred['vae'][mask], minlength=5).tolist(),
                         'predicted_counts_resampled': np.bincount(pred['resampled'][mask], minlength=5).tolist(),
                         'mean_probability_resampled': float(probabilities['resampled'][grader][mask, g].mean()),
                         'mean_probability_vae': float(probabilities['vae'][grader][mask, g].mean())}
                if grader == 'ensemble':
                    entry['loss_interval_95'] = paired_interval(ok['resampled'], ok['vae'], rng)
                    entry['reading'] = ('LOSES' if entry['loss'] > 0 and entry['mcnemar_p'] < gc.ALPHA
                                        else 'no significant loss')
                grades[str(g)] = entry
            results[grader] = {'overall': {v: {k: overall[v][k] for k in ('qwk', 'accuracy', 'macro_f1')} for v in pred},
                               'grades': grades}

        with open(folder / 'vae_predictions.csv', 'w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['id_code', 'grade', 'version', 'grader', 'predicted', 'p0', 'p1', 'p2', 'p3', 'p4'])
            for k, r in enumerate(images):
                for version in ('original',) + VERSIONS:
                    for grader in graders:
                        p = probabilities[version][grader][k]
                        writer.writerow([r['id_code'], r['diagnosis'], version, grader, int(p.argmax())] + [f'{x:.6f}' for x in p])

        e = results['ensemble']
        print('\nGrader: ensemble (mean of the classifiers\' probabilities)')
        print('grade images | recall original resampled  vae  | loss [95% interval]      McNemar lost/gained p | '
              'vae predicted as 0/1/2/3/4 | reading')
        for g, r in e['grades'].items():
            lo, hi = r['loss_interval_95']
            print(f"  {g}   {r['images']:4d}  |   {r['recall_original']:.3f}    {r['recall_resampled']:.3f}   {r['recall_vae']:.3f} | "
                  f"{r['loss']:+.3f} [{lo:+.3f}, {hi:+.3f}]   {r['mcnemar_lost_gained'][0]:3d}/{r['mcnemar_lost_gained'][1]:<3d} "
                  f"{gc.pvalue(r['mcnemar_p']):>6} | " + ' '.join(f'{x:3d}' for x in r['predicted_counts_vae'])
                  + f" | {r['reading']}")
        print('QWK (all grades, as in validation): ' + ' | '.join(
            f"{v} {e['overall'][v]['qwk']:.3f}" for v in ('original',) + VERSIONS)
              + ' ; accuracy ' + ' | '.join(f"{v} {e['overall'][v]['accuracy']:.3f}" for v in ('original',) + VERSIONS))
        print('\nEach classifier: recall per grade 0-4, resampled -> vae')
        for v in variants:
            gr = results[v]['grades']
            print(f'  {v} | ' + ' | '.join(f"g{g} {gr[g]['recall_resampled']:.2f} -> {gr[g]['recall_vae']:.2f}" for g in gr)
                  + f" | QWK {results[v]['overall']['resampled']['qwk']:.3f} -> {results[v]['overall']['vae']['qwk']:.3f}")
        seconds = time.perf_counter() - started
        summary = {'status': 'DONE', 'created_utc': datetime.now(timezone.utc).isoformat(), 'images': len(images),
                   'reading_rule': 'LOSES if recall(vae) < recall(resampled) with McNemar exact p < 0.05 (ensemble); '
                                   'fixed 11 Dec 2026 before the run',
                   'bootstrap': {'resamples': RESAMPLES, 'seed': SEED, 'interval': 'percentile 95%'},
                   'reproduction_check': reproduction,
                   'classifiers': [{k: m[k] for k in ('variant', 'run', 'best_epoch', 'checkpoint', 'checkpoint_sha256',
                                                       'boundary_weight')} for m in models],
                   'results': results, 'device': device.type, 'map_workers': workers, 'seconds': round(seconds, 1)}
        (folder / 'vae_grade_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print(f'\nVAE GRADING DONE | {len(images)} images x 2 versions in {seconds / 60:.1f} min | {folder}', flush=True)
        return 0
    except Exception as exc:
        print(f'VAE GRADING STOPPED | {type(exc).__name__}: {exc}', flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
