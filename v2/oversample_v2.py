r"""CP2 v2, Exp 3: the oversampling control for Exp 2a (added 17 Dec 2026).

Run from the project root (on SACF through v2/hpc/oversample.sbatch):
    python v2/oversample_v2.py --scheduler plateau                              # smoke check (default mode)
    python v2/oversample_v2.py --mode train --variant A3 --scheduler plateau
    python v2/oversample_v2.py --mode train --variant A3 --scheduler plateau --resume environment/data_audit/training_v2/<run>/last.pt

Exp 2a added 550 synthetic images to the training split, one per real training image of grades 1, 3 and 4
(236 + 124 + 190). Exp 3 adds the same 550 rows as a second copy of each of those real images, so Exp 2a and
Exp 3 differ only in what the 550 extra rows show (a new synthetic image or the same real image again):
  * each copy has the ID <id>_copy and reads the original's PNG, checked against its recorded SHA-256 on every
    read. Augmentation is seeded by (seed, epoch, image ID), so a copy and its original get different random
    views in the same epoch, as two draws of random oversampling would;
  * training loss: class weights from the real + copied rows, which equal the counts and weights of Exp 2a;
    validation loss (early stopping and the plateau schedule): real-only weights, as in Exp 1 and Exp 2a;
  * everything else is train_v2.py, imported and unchanged: the v1 model and data pipeline, boundary weight 50,
    plateau schedule, seed 42, up to 100 epochs, early stopping on the validation loss (patience 15), checkpoint on
    the highest validation QWK (macro-F1 tie-break), worker processes.
The record of the copies and this file's SHA-256 join the settings fingerprint, so Exp 3 needs its own smoke, and an
Exp 3 run can only be continued with this script (train_v2.py refuses it, and this script refuses other runs).
Run folders are environment/data_audit/training_v2/run_* like every v2 run; training_config_v2.json and
training_summary_v2.json carry 'oversampled_training_images'.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
for _folder in (PROJECT_ROOT, HERE):  # v1 modules live in the project root, v2 modules in v2/
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

import argparse
from datetime import datetime, timezone
import json
import math
import time
from uuid import uuid4

STARTED = time.perf_counter()
if __name__ == '__main__':
    print('Loading training libraries...', flush=True)
import torch
import train_v2 as tv     # imported unchanged: settings, smoke, training loop, checkpoints

t1, d, classifier, require, fingerprint = tv.t1, tv.d, tv.classifier, tv.require, tv.fingerprint

GRADES = ('1', '3', '4')          # the grades Exp 2a doubled
SUFFIX = '_copy'
SOURCE = 'oversampled_copy'
RULE = ('Exp 3, oversampling control for Exp 2a: one extra row for every real training image of grades 1, 3 and 4 '
        '(the counts Exp 2a added as synthetic images); the extra row reads the same PNG under the ID <id>_copy, so its '
        'augmentation differs from the original\'s; training class weights from real + copied rows, monitor weights '
        'real only')


def copied_rows(project):
    """One copy of every real training image of grades 1, 3 and 4, in ID order."""
    originals = sorted((r for r in project['rows']['train'] if r['diagnosis'] in GRADES), key=lambda r: r['id_code'])
    taken = {r['id_code'] for rows in project['rows'].values() for r in rows}
    rows = []
    for r in originals:
        image_id = r['id_code']
        copy_id = image_id + SUFFIX
        require(copy_id not in taken, f'{copy_id}: the copy ID is already a project image ID.')
        rows.append({'id_code': copy_id, 'diagnosis': r['diagnosis'], 'split': 'train', 'source': SOURCE,
                     'original_id': image_id,
                     'path': project['root'] / 'processed_images_384_v1' / (image_id + '.png'),
                     'output_sha256': project['processed'][image_id]['output_sha256']})
    require(rows, 'No training images of grades 1, 3 and 4.')
    return rows


def add_copies(project, weights, provenance, device):
    """The copied rows, the training class weights from real + copied rows, and the record that joins the core of
    the provenance (so the settings fingerprint, the smoke and the run all name Exp 3)."""
    rows = copied_rows(project)
    real = project['rows']['train']
    combined, counts = classifier.training_class_weights(real + rows)
    _, real_counts = classifier.training_class_weights(real)
    expected = [int(c) * (2 if str(g) in GRADES else 1) for g, c in enumerate(real_counts.tolist())]
    require(counts.tolist() == expected, 'Copied rows do not double grades 1, 3 and 4 exactly.')
    record = {'rule': RULE, 'grades': [int(g) for g in GRADES], 'copies': len(rows), 'id_suffix': SUFFIX,
              'counts_by_grade': [sum(r['diagnosis'] == str(g) for r in rows) for g in range(5)],
              'images_sha256': fingerprint([[r['id_code'], r['original_id'], r['output_sha256']] for r in rows]),
              'train_class_counts': counts.tolist(), 'train_class_weights': combined.tolist(),
              'monitor_class_weights': weights.tolist(),
              'code': {Path(__file__).name: d.sha256(Path(__file__))}}
    provenance['core']['oversampled_training_images'] = record
    provenance['core']['code_sha256'][Path(__file__).name] = d.sha256(Path(__file__))
    provenance['oversampled_training_images'] = record
    provenance['core_fingerprint'] = fingerprint(provenance['core'])
    return combined.to(device), rows


def copy_check(project, rows, cfg):
    """For one copy of each grade: it reads its original's PNG (hash-checked), has the original's label, gets a
    different augmentation from its original in the same epoch (epochs 0 and 1), and is the same image as its
    original without augmentation."""
    lookup = {r['id_code']: r for r in project['rows']['train']}
    picked = [next(r for r in rows if r['diagnosis'] == g) for g in GRADES]
    originals = [lookup[r['original_id']] for r in picked]
    n = len(picked)
    dataset = tv.TrainingImages(project, picked, cfg['seed'], verify_file_hash=True)
    dataset.rows = originals + picked                      # local view only
    for epoch in (0, 1):
        dataset.set_epoch(epoch)
        for i in range(n):
            a, b = dataset[i], dataset[n + i]
            require(a['label'] == b['label'] == int(originals[i]['diagnosis']) and b['id_code'] == picked[i]['id_code'],
                    f"{picked[i]['id_code']}: label or ID differs from its original.")
            require(not torch.equal(a['rgb'], b['rgb']),
                    f"{picked[i]['id_code']}: the copy got the same augmentation as its original in epoch {epoch}.")
    plain = tv.TrainingImages(project, picked, cfg['seed'], verify_file_hash=True)
    plain.rows = originals + picked
    plain.augment = None
    for i in range(n):
        require(torch.equal(plain[i]['rgb'], plain[n + i]['rgb']),
                f"{picked[i]['id_code']}: without augmentation the copy differs from its original.")
    return {'copies_checked': [r['id_code'] for r in picked], 'copy_reads_original_png_with_hash_check': True,
            'copy_label_equals_original': True, 'copy_augmentation_differs_from_original_epochs_0_1': True,
            'copy_equals_original_without_augmentation': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=PROJECT_ROOT, help='project root (default: folder above v2/)')
    parser.add_argument('--mode', choices=['smoke', 'train'], default='smoke')
    parser.add_argument('--scheduler', choices=tv.SCHEDULERS, required=True)
    parser.add_argument('--variant', choices=['A3'], help='Exp 3 trains A3 only (the variant of Exp 2a)')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--classifier-run', type=Path); parser.add_argument('--smoke-run', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--batch-size', type=int, choices=[1, 2, 4], default=2)
    parser.add_argument('--epochs', type=int, default=100); parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--backbone-lr', type=float, default=1e-5); parser.add_argument('--new-lr', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-4); parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--map-workers', type=int, default=None,
                        help='worker processes for augmentation, boundary map and superpixels '
                             '(default: CPUs - 1, at most 8; 0 = in the training process). Does not change results.')
    args = parser.parse_args(); output = None
    try:
        require(args.device != 'cuda' or torch.cuda.is_available(), 'CUDA unavailable.')
        device = torch.device('cuda' if args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available()) else 'cpu')
        require(args.epochs >= 2 and args.patience > 0 and 0 <= args.seed < 2**32, 'Invalid epoch/patience/seed setting.')
        require(all(math.isfinite(v) for v in (args.backbone_lr, args.new_lr, args.weight_decay)) and
                0 < args.backbone_lr < args.new_lr and args.weight_decay >= 0, 'Need 0 < backbone LR < new LR and decay >= 0.')
        require((args.mode == 'smoke' and args.variant is None and args.resume is None) or
                (args.mode == 'train' and args.variant is not None), 'Smoke checks all variants; train requires --variant A3.')
        workers = tv.default_workers() if args.map_workers is None else args.map_workers
        require(0 <= workers <= 64, 'Invalid --map-workers (0-64).')
        cfg = {**tv.SETTINGS, 'batch_size': args.batch_size, 'accumulation_steps': 4 // args.batch_size,
               'epochs': args.epochs, 'patience': args.patience, 'backbone_lr': args.backbone_lr,
               'new_lr': args.new_lr, 'weight_decay': args.weight_decay, 'seed': args.seed,
               'scheduler_name': args.scheduler}
        torch.set_num_threads(min(4, torch.get_num_threads())); t1.seed_runtime(cfg['seed'])
        print(f'Image preparation: {workers} worker process{"es" if workers > 1 else ""}' if workers else
              'Image preparation: in the training process (no worker processes)', flush=True)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        root = args.root.resolve()
        project, weights, ids, provenance = tv.load_context(root, args.classifier_run, cfg, device)
        train_weights, copies = add_copies(project, weights, provenance, device)
        record = provenance['oversampled_training_images']
        print(f"Exp 3 oversampling: {record['copies']} copied rows (per grade {record['counts_by_grade']}) | "
              f"training images per epoch {len(project['rows']['train']) + len(copies)} | "
              f"training weights {[round(w, 3) for w in record['train_class_weights']]} | "
              f"monitor weights (real only) {[round(w, 3) for w in record['monitor_class_weights']]}", flush=True)
        resume = copies_checked = None
        if args.mode == 'smoke':
            copies_checked = copy_check(project, copies, cfg)
        else:
            try:
                smoke_source = tv.find_smoke_run(root, args.smoke_run, provenance['core_fingerprint'], workers)
            except ValueError:
                raise ValueError('A matching Exp 3 smoke PASS is required (same settings, code, data, copied rows, versions '
                                 'and device; with worker processes, a smoke that ran with worker processes). Run: sbatch '
                                 '~/CP2/v2/hpc/oversample.sbatch smoke') from None
            provenance['upstream_smoke_run'] = str(smoke_source)
            if args.resume is not None:
                resume = (args.resume if args.resume.is_absolute() else root / args.resume).resolve()
                require(resume.is_file() and resume.name == 'last.pt', 'Resume requires an existing last.pt (not best/smoke).')
                require(resume.parent.parent == (root / 'environment/data_audit' / tv.VERSION).resolve(),
                        'Resume checkpoint must belong to this project training_v2 run directory.')
                output = resume.parent
                existing = json.loads((output / 'training_config_v2.json').read_text(encoding='utf-8'))
                require(existing.get('oversampled_training_images') == record,
                        'This run is not an Exp 3 run with these copied rows; continue it with the script that started it.')
                require(existing['mode'] == 'train' and existing['variant'] == args.variant and
                        existing['scheduler_name'] == args.scheduler and
                        existing['core_fingerprint'] == provenance['core_fingerprint'], 'Resume run configuration differs.')
        if output is None:
            output = root / 'environment/data_audit' / tv.VERSION / ('run_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:6])
            output.mkdir(parents=True, exist_ok=False)
            d.write_json(output / 'training_config_v2.json', {'version': tv.VERSION, 'mode': args.mode, 'variant': args.variant,
                                                               'scheduler_name': args.scheduler, 'settings': cfg,
                                                               'map_workers_first_process': workers, **provenance})
        with t1.Progress() as progress:
            if args.mode == 'smoke':
                summary = tv.smoke_check(project, weights, train_weights, ids, provenance, cfg, device, output, progress, workers, copies)
            else:
                summary = tv.fit(project, weights, train_weights, provenance, cfg, args.variant, device, output, progress, workers,
                                 copies, resume)
        # train_v2 handles the extra rows through its synthetic-image path; name them correctly in the summary.
        name = 'smoke_summary_v2.json' if args.mode == 'smoke' else 'training_summary_v2.json'
        summary.update(oversampled_training_images=record, oversampled_copies=len(copies))
        if args.mode == 'smoke':
            summary['checks'].update(copies_checked)
            summary['checks_note'] = "The 'synthetic_*' checks ran on the copied rows (Exp 3 has no synthetic images)."
        else:
            summary.update(synthetic_images=0)
        d.write_json(output / name, summary)
        if args.mode == 'smoke':
            c = summary['checks']
            print(f'\nEXP 3 SMOKE CHECK: PASS | scheduler={args.scheduler} (technical checks only; formal training not started)')
            print('Plateau schedule vs reference: PASS | Early stop on validation loss: PASS | Checkpoint on QWK: PASS | '
                  'All active module updates: PASS | CNN BN train: PASS | Probabilities: PASS')
            print(f"Boundary weight: A1/A3 = {tv.BOUNDARY_WEIGHT['boundary_slic']:g} | superpixels match: PASS")
            if workers:
                print(f"Worker processes: {workers} | worker output = serial output, bit for bit: PASS ({c['worker_check_items']} items)")
            print(f"Copied rows: {len(copies)} | labels, hashes, augmentation, class weights: PASS ({c['synthetic_check_items']} items) | "
                  f"copy vs original: other augmentation, same image without augmentation: PASS")
            print('Model/optimizer/scheduler/RNG checkpoint restore: PASS | Validation/test images read: 0')
        else:
            print(f'\nTRAINING COMPLETE | Exp 3 {args.variant} | {args.scheduler} | epochs {summary["epochs_completed"]} | '
                  f'best QWK epoch {summary["best_epoch"]} | stopped early: {summary["stopped_early"]} | '
                  f'copied rows: {len(copies)} | training images per epoch {summary["train_images"]} | test images read: 0')
        print(f'Total elapsed: {time.perf_counter() - STARTED:.1f}s\nSaved: {output}')
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        message = f'{type(exc).__name__}: {exc}'
        print(f'\nTRAINING RUN STOPPED | {message}', flush=True)
        if output is not None:
            d.write_json(output / ('interruption_' + uuid4().hex[:6] + '.json'), {'status': 'STOPPED', 'error': message,
                         'note': 'Existing atomic epoch checkpoints remain intact. No silent setting fallback.'})
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
