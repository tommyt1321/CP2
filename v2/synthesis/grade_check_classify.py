r"""Grade check, part 2: grade the generated images with the Exp 1 classifiers.

    ~/envs/cp2/bin/python ~/CP2/v2/synthesis/grade_check_classify.py --check <folder of part 1> --classifier-runs <run> [<run> ...]

The classifiers are the Exp 1 runs (A0-A3, trained on real training images only;
environment/data_audit/training_v2/run_*), each at its kept checkpoint (best_checkpoint in training_summary_v2.json,
highest validation QWK). The ensemble is the mean of their softmax probabilities.

Each image is prepared like a validation image in train_v2.py: 512 -> 384 with Pillow LANCZOS (the classifier's
input size, the resize planned for synthetic training images), no augmentation, ImageNet normalisation, then the
boundary map and superpixels with the v2 boundary weight of the method (plain SLIC 0 for A0/A2, boundary-aware
SLIC 50 for A1/A3), in worker processes, in batches of 2.

Check before grading: the first 4 images of the saved validation order go through this same path (this script's
image class, batches of 2), and every classifier's logits must equal the logits saved in its best-epoch
validation_epoch_XXXX.npz within 1e-3; the image class must also give the same tensors as dataset_v1.AptosDataset.
Validation images are read only for this check; test images are never read.

Real-image reference, from the saved best-epoch validation files (no rerun): per classifier and for the ensemble,
the share of real validation images of each grade predicted as each grade.

Per checkpoint and grade, for every grader:
  agreement  share of the grade's synthetic images predicted as that grade
  control    share of the other grades' synthetic images (same checkpoint) predicted as that grade
  ratio      agreement / the same grader's recall on real validation images of the grade
  QWK        quadratic weighted kappa between the LoRA grade and the predicted grade, every grade weighted equally;
             the real reference is the same on validation images of grades 1-4
Tests on the ensemble: agreement > control, Fisher's exact test (one-sided); agreement vs the real recall, Fisher's
exact test (two-sided); checkpoints of one grade compared with McNemar's exact test on the paired seeds (two-sided).

Decision rule (fixed 10 Dec 2026, before any result), on the ensemble, alpha 0.05:
  PASS  agreement > control, and agreement not significantly lower than the real recall
  WEAK  agreement > control, but significantly lower than the real recall
  FAIL  agreement not above control
  (HIGH: significantly above the real recall - a sign of copied training images; check the copy check)
  Checkpoint per grade: among the PASS checkpoints (else the WEAK ones) the one with the highest agreement,
  or the earliest checkpoint whose agreement is not significantly different from it (McNemar).

Outputs in the check folder: predictions.csv (one row per image and grader: predicted grade and the five
probabilities), grade_check_summary.json.
"""
import argparse
import csv
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
PROJECT_ROOT = V2.parent
for folder in (PROJECT_ROOT, V2):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import numpy as np
import torch
from PIL import Image

import train_v2 as t2

d = t2.d
t1 = t2.t1
classifier = t2.classifier
require = t2.require
GRADES = (1, 2, 3, 4)
BATCH = 2               # the validation batch size of the Exp 1 runs
CHECK_IMAGES = 4        # first validation images used for the reproduction check (two batches of 2)
LOGIT_TOLERANCE = 1e-3
ALPHA = 0.05


class ImageFiles(d.AptosDataset):
    """dataset_v1.AptosDataset as for validation images (no augmentation), reading the images from given files.
    Square images larger than 384 x 384 are resized to 384 x 384 with Pillow LANCZOS first."""

    def __init__(self, rows):
        super().__init__({'root': None, 'rows': {'validation': rows}, 'processed': {}}, 'validation', seed=d.SEED)
        self.paths = {r['id_code']: Path(r['path']) for r in rows}
        require(len(self.paths) == len(rows), 'Image names must be unique.')

    def read_image(self, image_id):
        with Image.open(self.paths[image_id]) as source:
            source.load()
            require(source.mode == 'RGB' and source.size[0] == source.size[1] >= d.SIZE,
                    f'{image_id}: expected a square RGB image of at least {d.SIZE} px; got {source.mode} {source.size}.')
            image = source.copy()
        if image.size != (d.SIZE, d.SIZE):
            image = image.resize((d.SIZE, d.SIZE), Image.Resampling.LANCZOS)
        return image


# ---------------------------------------------------------------- classifiers
def load_classifier(run, device):
    run = Path(run).resolve()
    summary = json.loads((run / 'training_summary_v2.json').read_text(encoding='utf-8'))
    require(summary.get('status') == 'TRAINING_COMPLETE' and summary.get('mode') == 'train',
            f'{run.name}: not a finished training run.')
    variant = summary['variant']
    method = classifier.ABLATIONS[variant][0]
    weight = t2.BOUNDARY_WEIGHT[method]
    epoch = int(summary['best_epoch'])
    name = summary['best_checkpoint']
    require(name == f'best_epoch_{epoch:04d}.pt' and summary.get('boundary_weight') == weight,
            f'{run.name}: unexpected kept checkpoint or boundary weight.')
    path = run / name
    payload = torch.load(path, map_location='cpu', weights_only=True)
    require(payload.get('version') == t2.VERSION and payload.get('variant') == variant and
            payload.get('boundary_weight') == weight and payload.get('epoch_completed') == epoch,
            f'{run.name}: the checkpoint does not match its training summary.')
    model = classifier.RegionalDRModel(variant, pretrained=False, seed=42)
    model.load_state_dict(payload['model'], strict=True)
    model.to(device).eval()
    del payload
    npz = run / f'validation_epoch_{epoch:04d}.npz'
    with np.load(npz) as saved:
        validation = {k: saved[k] for k in ('id_codes', 'labels', 'predictions', 'logits', 'probabilities')}
    require(np.array_equal(validation['probabilities'].argmax(1), validation['predictions']),
            f'{npz.name}: predictions do not match the saved probabilities.')
    return {'variant': variant, 'method': method, 'boundary_weight': weight, 'model': model, 'run': str(run),
            'best_epoch': epoch, 'checkpoint': name, 'checkpoint_sha256': d.sha256(path),
            'validation_file': npz.name, 'validation_sha256': d.sha256(npz), 'validation': validation}


@torch.no_grad()
def logits_for(models, dataset, workers, device):
    """Logits of every classifier for every image of the dataset, in dataset order (float64, as saved by train_v2)."""
    batches = t2.validation_batches(len(dataset), BATCH)
    out = {m['variant']: [] for m in models}
    for method in t2.BOUNDARY_WEIGHT:
        users = [m for m in models if m['method'] == method]
        if not users:
            continue
        with t2.worker_feed(dataset, method, batches, workers):
            for indices in batches:
                batch = t2.prepare_microbatch(dataset, indices, method, device)
                require(batch['ids'] == [dataset.rows[i]['id_code'] for i in indices], 'Image order changed.')
                for m in users:
                    logits = m['model'](batch['cnn'], batch['maps'], segmentation_method=method)['logits']
                    out[m['variant']].append(logits.detach().double().cpu())
    return {v: torch.cat(parts).numpy() for v, parts in out.items()}


def reproduction_check(models, root, workers, device):
    """This script's path gives the saved validation logits back for the first validation images."""
    first = models[0]['validation']
    for m in models[1:]:
        require(np.array_equal(m['validation']['id_codes'], first['id_codes']) and
                np.array_equal(m['validation']['labels'], first['labels']),
                'The classifier runs were validated on different images.')
    ids = [str(i) for i in first['id_codes'][:CHECK_IMAGES]]
    project = d.load_project(root)
    lookup = {r['id_code']: r for r in project['rows']['validation']}
    require(all(i in lookup for i in ids), 'The saved validation images are not in the validation split.')
    rows = [{'id_code': i, 'diagnosis': lookup[i]['diagnosis'], 'path': project['root'] / 'processed_images_384_v1' / f'{i}.png'}
            for i in ids]
    files = ImageFiles(rows)
    official = d.AptosDataset(project, 'validation', seed=d.SEED, verify_file_hash=True)
    official.rows = [lookup[i] for i in ids]  # local view of the four images only
    for k in range(len(ids)):
        a, b = files[k], official[k]
        require(torch.equal(a['rgb'], b['rgb']) and torch.equal(a['cnn'], b['cnn']) and a['label'] == b['label'],
                f'{ids[k]}: this script prepares the image differently from dataset_v1.')
    logits = logits_for(models, files, workers, device)
    differences = {}
    for m in models:
        diff = float(np.abs(logits[m['variant']] - m['validation']['logits'][:len(ids)]).max())
        require(diff <= LOGIT_TOLERANCE, f"{m['variant']}: logits differ from the saved validation logits by {diff:.2e} "
                                         f'(allowed {LOGIT_TOLERANCE:g}); grading stopped.')
        differences[m['variant']] = diff
    return {'images': ids, 'image_class_equals_dataset_v1': True, 'tolerance': LOGIT_TOLERANCE,
            'max_abs_logit_difference': differences}


# ---------------------------------------------------------------- measures
def share_rows(targets, predictions):
    """Share of images of each target grade 1-4 predicted as each grade 0-4 (None for a grade without images)."""
    rows = {}
    for g in GRADES:
        mask = targets == g
        rows[g] = (np.bincount(predictions[mask], minlength=5) / mask.sum()).tolist() if mask.any() else None
    return rows


def qwk_equal_weight(rows):
    """Quadratic weighted kappa (5 classes) from per-grade shares, every target grade weighted equally."""
    present = [g for g in GRADES if rows[g] is not None]
    if len(present) < 2:
        return None
    observed = np.zeros((5, 5))
    for g in present:
        observed[g] = rows[g]
    observed /= observed.sum()
    weights = np.array([[(i - j) ** 2 for j in range(5)] for i in range(5)]) / 16.
    expected = np.outer(observed.sum(1), observed.sum(0))
    return float(1. - (weights * observed).sum() / (weights * expected).sum())


def control_share(rows, g):
    """Mean share of the other grades' images predicted as grade g."""
    others = [rows[h][g] for h in GRADES if h != g and rows[h] is not None]
    return float(np.mean(others)) if others else None


def fisher_greater(a, n1, b, n2):
    """One-sided Fisher exact test: is a/n1 larger than b/n2? P(X >= a) for the hypergeometric distribution."""
    total, hits = n1 + n2, a + b
    denominator = math.comb(total, n1)
    p = sum(math.comb(hits, x) * math.comb(total - hits, n1 - x) for x in range(a, min(hits, n1) + 1)) / denominator
    return min(1., p)


def fisher_two_sided(a, n1, b, n2):
    """Two-sided Fisher exact test of a/n1 against b/n2: the probability of all tables with the same margins
    that are no more likely than the observed one (exact integer arithmetic)."""
    total, hits = n1 + n2, a + b
    weights = [math.comb(hits, x) * math.comb(total - hits, n1 - x) for x in range(max(0, hits - n2), min(hits, n1) + 1)]
    observed = math.comb(hits, a) * math.comb(total - hits, n1 - a)
    return min(1., sum(w for w in weights if w <= observed) / math.comb(total, n1))


def category(p_control, p_real, agreement, recall):
    """PASS / WEAK / FAIL of the decision rule, and whether agreement is significantly above the real recall."""
    if p_control is None or p_control >= ALPHA:
        return 'FAIL', False
    if p_real is not None and p_real < ALPHA:
        return ('WEAK', False) if agreement < recall else ('PASS', True)
    return 'PASS', False


def choose_checkpoint(steps, categories, agreements, mcnemar_p):
    """Among the PASS checkpoints (else the WEAK ones): the highest agreement (a tie goes to the earlier one), or the
    earliest checkpoint whose agreement is not significantly different from it. Returns (step, level) or (None, 'FAIL')."""
    for level in ('PASS', 'WEAK'):
        pool = [s for s in steps if categories[s] == level]
        if pool:
            best = max(pool, key=lambda s: (agreements[s], -s))
            for s in sorted(pool):
                if s == best or mcnemar_p[(min(s, best), max(s, best))] >= ALPHA:
                    return s, level
    return None, 'FAIL'


def mcnemar_exact(b, c):
    """Two-sided exact McNemar test on the discordant pairs b and c."""
    n = b + c
    if n == 0:
        return 1.
    return min(1., 2. * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def describe(targets, predictions, probabilities, real_recall):
    rows = share_rows(targets, predictions)
    grades = {}
    for g in GRADES:
        if rows[g] is None:
            continue
        mask = targets == g
        agreement = rows[g][g]
        recall = real_recall.get(g)
        grades[g] = {'images': int(mask.sum()), 'counts': np.bincount(predictions[mask], minlength=5).tolist(),
                     'agreement': agreement, 'control': control_share(rows, g),
                     'ratio_to_real_recall': agreement / recall if recall else None,
                     'within_one_grade': float(sum(rows[g][max(0, g - 1):g + 2])), 'predicted_0': rows[g][0],
                     'mean_probability_of_grade': float(probabilities[mask, g].mean())}
    return {'qwk_equal_weight': qwk_equal_weight(rows), 'grades': grades}


def real_reference(labels, predictions):
    rows = share_rows(labels, predictions)
    return {'rows': {g: rows[g] for g in GRADES}, 'recall': {g: rows[g][g] for g in GRADES if rows[g] is not None},
            'control': {g: control_share(rows, g) for g in GRADES},
            'qwk_equal_weight': qwk_equal_weight(rows),
            'validation_images': {g: int((labels == g).sum()) for g in GRADES}}


def fmt(value, digits=3):
    return '  -  ' if value is None else f'{value:.{digits}f}'


def pvalue(p):
    return '<0.001' if p < 0.001 else f'{p:.3f}'


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', type=Path, required=True, help='folder written by grade_check_generate.py')
    parser.add_argument('--classifier-runs', type=Path, nargs='+', required=True, help='Exp 1 run folders (A0-A3)')
    parser.add_argument('--root', type=Path, default=PROJECT_ROOT, help='project root (default: folder above v2/)')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--map-workers', type=int, default=None,
                        help='worker processes for the boundary map and superpixels (default: CPUs - 1, at most 8)')
    args = parser.parse_args()
    started = time.perf_counter()
    try:
        check = args.check.resolve()
        require((check / 'generated.csv').is_file() and (check / 'generate_summary.json').is_file(),
                f'{check}: run grade_check_generate.py first.')
        require(not (check / 'grade_check_summary.json').exists(), f'{check} is already graded.')
        require(args.device != 'cuda' or torch.cuda.is_available(), 'CUDA unavailable.')
        device = torch.device('cuda' if args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available()) else 'cpu')
        workers = t2.default_workers() if args.map_workers is None else args.map_workers
        require(0 <= workers <= 64, 'Invalid --map-workers (0-64).')
        torch.set_num_threads(min(4, torch.get_num_threads()))
        t1.seed_runtime(42)
        generated = json.loads((check / 'generate_summary.json').read_text(encoding='utf-8'))
        with (check / 'generated.csv').open(encoding='utf-8', newline='') as stream:
            images = list(csv.DictReader(stream))
        require(len(images) == generated['images'] > 0, 'generated.csv does not match generate_summary.json.')
        for r in images:
            r['path'] = check / r['file']
            r['diagnosis'] = r['grade']
            r['id_code'] = r['image_id']

        models = [load_classifier(run, device) for run in args.classifier_runs]
        variants = [m['variant'] for m in models]
        require(len(set(variants)) == len(variants), f'One run per variant; got {variants}.')
        print(f'Grade check grading | {len(images)} images | classifiers {", ".join(variants)} + ensemble | '
              f'device {device.type} | worker processes: {workers}', flush=True)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)

        t0 = time.perf_counter()
        reproduction = reproduction_check(models, args.root.resolve(), workers, device)
        print('Reproduction check (first 4 validation images): logits equal the saved validation logits | max difference '
              + ', '.join(f'{v} {x:.1e}' for v, x in reproduction['max_abs_logit_difference'].items())
              + f' | image preparation equals dataset_v1: PASS | {time.perf_counter() - t0:.0f} s', flush=True)

        t0 = time.perf_counter()
        logits = logits_for(models, ImageFiles(images), workers, device)
        grading_seconds = time.perf_counter() - t0
        graders = variants + (['ensemble'] if len(models) > 1 else [])
        probabilities = {v: torch.softmax(torch.from_numpy(logits[v]), -1).numpy() for v in variants}
        real_probabilities = {m['variant']: m['validation']['probabilities'] for m in models}
        if len(models) > 1:
            probabilities['ensemble'] = np.mean([probabilities[v] for v in variants], axis=0)
            real_probabilities['ensemble'] = np.mean([real_probabilities[v] for v in variants], axis=0)
        labels = models[0]['validation']['labels'].astype(np.int64)
        real = {v: real_reference(labels, real_probabilities[v].argmax(1)) for v in graders}

        targets = np.array([int(r['grade']) for r in images])
        steps_all = np.array([int(r['step']) for r in images])
        seeds_all = np.array([int(r['seed']) for r in images])
        steps = sorted(set(steps_all.tolist()))
        present = sorted(set(targets.tolist()))
        synthetic = {}
        for v in graders:
            predicted = probabilities[v].argmax(1)
            synthetic[v] = {s: describe(targets[steps_all == s], predicted[steps_all == s], probabilities[v][steps_all == s],
                                        real[v]['recall']) for s in steps}

        # tests on the ensemble (or the only classifier)
        main_grader = graders[-1]
        predicted = probabilities[main_grader].argmax(1)
        correct = predicted == targets
        fisher, mcnemar = {}, {}
        for s in steps:
            fisher[s] = {}
            for g in present:
                own = (steps_all == s) & (targets == g)
                other = (steps_all == s) & (targets != g)
                if other.any():
                    fisher[s][g] = fisher_greater(int((predicted[own] == g).sum()), int(own.sum()),
                                                  int((predicted[other] == g).sum()), int(other.sum()))
        for g in present:
            mcnemar[g] = {}
            for i, a in enumerate(steps):
                for b in steps[i + 1:]:
                    first = {int(k): bool(c) for k, c in zip(seeds_all[(steps_all == a) & (targets == g)],
                                                             correct[(steps_all == a) & (targets == g)])}
                    second = {int(k): bool(c) for k, c in zip(seeds_all[(steps_all == b) & (targets == g)],
                                                              correct[(steps_all == b) & (targets == g)])}
                    paired = sorted(set(first) & set(second))
                    only_a = sum(first[k] and not second[k] for k in paired)
                    only_b = sum(second[k] and not first[k] for k in paired)
                    mcnemar[g][f'{a} vs {b}'] = {'pairs': len(paired), 'only_first_correct': only_a,
                                                 'only_second_correct': only_b, 'p': mcnemar_exact(only_a, only_b)}

        # decision rule: agreement vs control and vs the real recall, then the checkpoint per grade
        real_predicted = real_probabilities[main_grader].argmax(1)
        real_counts = {g: {'correct': int(((labels == g) & (real_predicted == g)).sum()), 'images': int((labels == g).sum())}
                       for g in GRADES}
        versus_real, categories, chosen = {}, {}, {}
        for s in steps:
            versus_real[s], categories[s] = {}, {}
            for g in present:
                own = (steps_all == s) & (targets == g)
                hits, n = int((predicted[own] == g).sum()), int(own.sum())
                k, m = real_counts[g]['correct'], real_counts[g]['images']
                versus_real[s][g] = fisher_two_sided(hits, n, k, m) if m else None
                level, high = category(fisher[s].get(g), versus_real[s][g], hits / n, k / m if m else None)
                categories[s][g] = {'result': level, 'significantly_above_real_recall': high}
        for g in present:
            pairs = {tuple(int(x) for x in key.split(' vs ')): t['p'] for key, t in mcnemar[g].items()}
            step, level = choose_checkpoint(steps, {s: categories[s][g]['result'] for s in steps},
                                            {s: synthetic[main_grader][s]['grades'][g]['agreement'] for s in steps}, pairs)
            chosen[g] = {'checkpoint': step, 'result': level}

        with (check / 'predictions.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['image_id', 'grade', 'step', 'seed', 'grader', 'predicted', 'p0', 'p1', 'p2', 'p3', 'p4'])
            for k, r in enumerate(images):
                for v in graders:
                    p = probabilities[v][k]
                    writer.writerow([r['image_id'], r['grade'], r['step'], r['seed'], v, int(p.argmax())]
                                    + [f'{x:.6f}' for x in p])

        # ---- printed report
        label = 'ensemble (mean of the classifiers\' probabilities)' if main_grader == 'ensemble' else main_grader
        rr = real[main_grader]
        print(f'\nGrader: {label}')
        print('Real validation images, grades 1-4: recall ' + ' | '.join(f'g{g} {fmt(rr["recall"].get(g))}' for g in GRADES)
              + ' ; control ' + ' | '.join(f'g{g} {fmt(rr["control"][g])}' for g in GRADES)
              + f' ; QWK (grades equal weight) {fmt(rr["qwk_equal_weight"])}')
        print('grade step  agree  ratio  control  p(>control)  p(vs real)  result | pred0  within1  meanP | predicted as 0/1/2/3/4')
        for g in present:
            for s in steps:
                x = synthetic[main_grader][s]['grades'][g]
                p, q, c = fisher[s].get(g), versus_real[s][g], categories[s][g]
                print(f'  {g}  {s:5d}  {fmt(x["agreement"])}  {fmt(x["ratio_to_real_recall"], 2):>5}  {fmt(x["control"])}   '
                      f'{pvalue(p) if p is not None else "  -  ":>6}      {pvalue(q) if q is not None else "  -  ":>6}   '
                      f'{c["result"] + ("+HIGH" if c["significantly_above_real_recall"] else ""):<9}| {fmt(x["predicted_0"], 2)}   '
                      f'{fmt(x["within_one_grade"], 2)}    {fmt(x["mean_probability_of_grade"], 2)} | '
                      + ' '.join(f'{c:3d}' for c in x['counts']))
        print('QWK, LoRA grade vs predicted grade (grades equal weight): '
              + ' | '.join(f'step {s} {fmt(synthetic[main_grader][s]["qwk_equal_weight"])}' for s in steps)
              + f' | real validation {fmt(rr["qwk_equal_weight"])}')
        if len(steps) > 1:
            print('Checkpoints compared on the same seeds (McNemar, agreement): '
                  + ' ; '.join(f'g{g} ' + ', '.join(f'{pair} p={pvalue(t["p"])} ({t["only_first_correct"]}/{t["only_second_correct"]})'
                                                     for pair, t in mcnemar[g].items()) for g in present))
        print('Decision (rule above): ' + ' | '.join(
            f'g{g} ' + (f'checkpoint {chosen[g]["checkpoint"]} {chosen[g]["result"]}' if chosen[g]['checkpoint'] else 'FAIL at every checkpoint')
            for g in present))
        if any(categories[s][g]['significantly_above_real_recall'] for s in steps for g in present):
            print('HIGH: agreement significantly above the real recall at least once - check the copy check before use.')
        if len(models) > 1:
            print('\nEach classifier: agreement (ratio to its real recall); last column QWK')
            for v in variants:
                for s in steps:
                    cells = []
                    for g in present:
                        x = synthetic[v][s]['grades'][g]
                        cells.append(f'g{g} {fmt(x["agreement"], 2)} ({fmt(x["ratio_to_real_recall"], 2)})')
                    print(f'  {v} {s:5d} | ' + ' | '.join(cells) + f' | QWK {fmt(synthetic[v][s]["qwk_equal_weight"])} '
                          f'(real {fmt(real[v]["qwk_equal_weight"])})')
        print('\nCopy check (cosine to the nearest training image of the grade): '
              + ' | '.join(f'g{x["grade"]} {x["step"]} mean {x["max_cosine_mean"]:.3f} max {x["max_cosine_max"]:.3f}'
                           for x in generated['sets']))

        elapsed = time.perf_counter() - started
        summary = {'created_utc': datetime.now(timezone.utc).isoformat(), 'status': 'COMPLETE', 'check_folder': str(check),
                   'images': len(images), 'grades': present, 'steps': steps,
                   'preparation': 'validation preparation of train_v2: 512 -> 384 Pillow LANCZOS, no augmentation, '
                                  'ImageNet normalisation, boundary map, superpixels with the v2 boundary weight, '
                                  f'batches of {BATCH}',
                   'classifiers': [{k: m[k] for k in ('variant', 'method', 'boundary_weight', 'run', 'best_epoch', 'checkpoint',
                                                      'checkpoint_sha256', 'validation_file', 'validation_sha256')}
                                   for m in models],
                   'ensemble': 'mean of the softmax probabilities of the classifiers' if len(models) > 1 else None,
                   'tests_on': main_grader, 'reproduction_check': reproduction, 'real_reference': real,
                   'synthetic': synthetic, 'fisher_agreement_greater_than_control': fisher,
                   'mcnemar_between_checkpoints': mcnemar,
                   'rule': {'alpha': ALPHA, 'grader': main_grader,
                            'PASS': 'agreement > control (Fisher, one-sided) and not significantly lower than the real recall (Fisher, two-sided)',
                            'WEAK': 'agreement > control but significantly lower than the real recall',
                            'FAIL': 'agreement not above control',
                            'HIGH': 'agreement significantly above the real recall (possible copies)',
                            'checkpoint': 'among PASS (else WEAK) checkpoints: highest agreement, or the earliest checkpoint not '
                                          'significantly different from it (McNemar, paired seeds)'},
                   'real_recall_counts': real_counts, 'fisher_agreement_vs_real_recall': versus_real,
                   'results': categories, 'chosen_checkpoint': chosen, 'copy_check_sets': generated['sets'],
                   'device': device.type, 'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                   'cuda_peak_allocated_mib': torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else None,
                   'map_workers': workers, 'grading_seconds': round(grading_seconds, 1),
                   'versions': {'python': platform.python_version(), 'torch': torch.__version__, 'numpy': np.__version__},
                   'code_sha256': {Path(__file__).name: d.sha256(Path(__file__)), 'train_v2.py': d.sha256(V2 / 'train_v2.py')},
                   'elapsed_seconds': round(elapsed, 1)}
        d.write_json(check / 'grade_check_summary.json', summary)
        print(f'\nGRADING DONE | {len(images)} images x {len(graders)} graders in {grading_seconds / 60:.1f} min '
              f'(total {elapsed / 60:.1f} min) | {check}', flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        print(f'GRADING STOPPED | {type(exc).__name__}: {exc}', flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
