r"""CP2 v2: the five v2 classifiers on the APTOS test split and on the IDRiD external cohorts.

In ~/CP2 (on SACF through v2/hpc/evaluate.sbatch):
    python v2/evaluate_v2.py                 # steps 1-5
    python v2/evaluate_v2.py --check-only    # step 1 only: no image decoded, no model output computed

Models: the validation-selected checkpoint (highest validation QWK, macro-F1 tie-break) of
    Exp1_A0 .. Exp1_A3   v2 runs on the real training images (9 Dec 2026)
    Exp2a_A3             A3 with the 550 synthetic training images of manifest_2a (12 Dec 2026)

Each step starts only after the previous one passed:
 1. Inputs. Training records and checkpoints of the five runs (selection rule replayed from the history, strict
    load, boundary weight), APTOS split records and model code unchanged since training, and the IDRiD cohort
    records and 507 processed images against their recorded SHA-256 (bytes hashed, nothing decoded).
 2. Validation reproduction. Each model predicts the 527 validation images again through the training code path;
    the logits must match the ones saved during training for the selected epoch (validation_epoch_XXXX.npz).
 3. APTOS test: the 524 test images, once per model.
 4. IDRiD: the 507-image union once per model, scored as the primary cohort (502) and the sensitivity cohort (507).
 5. Metrics from the saved logits, paired bootstrap (Exp2a_A3 minus Exp1_A3), tables, one archive to download.

IDRiD images and cohorts are those of the v1 external evaluation (idrid_evaluate_v1.py), unchanged: the same
processed 384 x 384 grading images (dark side bands kept), the same five precaution exclusions, the same reading
and normalisation (idrid_evaluate_v1.ExternalDataset). Superpixels use the v2 boundary weight, which each
checkpoint stores (A1/A3 50, A0/A2 0). No training, tuning, threshold fitting, test-time augmentation or
checkpoint choice happens here; the training runs and the data are only read.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))  # v1 modules live in the project root

import argparse
import csv
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import PureWindowsPath
import platform
import tarfile
import time
from uuid import uuid4

STARTED = time.perf_counter()
if __name__ == '__main__':
    print('Loading evaluation libraries...', flush=True)
import numpy as np
import PIL
import torch
import train_v2 as tv          # v2 boundary weight, worker processes, validation pass of the training runs
import evaluate_v1 as ev       # v1 metric definitions (QWK, macro-F1, precision, recall), runtime versions
import idrid_evaluate_v1 as ie # v1 IDRiD cohort rules, constants and image reader

t1, d, classifier, require = tv.t1, tv.d, tv.classifier, tv.require

VERSION = 'evaluation_v2'
TRAINING = 'environment/data_audit/training_v2'
OUTPUT = 'environment/data_audit/evaluation_v2'
SEED = 42
EXP1_CODE = '5f4f67d6321e28675b226a76f2ab04d7d1611de410875f9ce3306858bdfbe94c'   # train_v2.py of the Exp 1 runs
EXP2_CODE = '60821dc75e1624dc37b468a361fdf0fe861ab59db314a18e06372dbb1061fa46'   # train_v2.py of the Exp 2a run
# label: (run folder, variant, selected epoch, SHA-256 of train_v2.py at training, synthetic manifest or None)
MODELS = {
    'Exp1_A0': ('run_20261209_174545_c44a43', 'A0', 35, EXP1_CODE, None),
    'Exp1_A1': ('run_20261209_174545_5d4ac2', 'A1', 24, EXP1_CODE, None),
    'Exp1_A2': ('run_20261209_174542_e91431', 'A2', 24, EXP1_CODE, None),
    'Exp1_A3': ('run_20261209_174545_aae753', 'A3', 24, EXP1_CODE, None),
    'Exp2a_A3': ('run_20261212_062625_661b86', 'A3', 8, EXP2_CODE,
                 ('environment/synthesis_v2/final/final_9491/manifest_2a.csv',
                  'd72a57793b4a282505356dc153852433a3174ef1782172d21e2900c0354377fb', 550)),
}
CONTRAST = ('Exp2a_A3', 'Exp1_A3')     # paired bootstrap: first minus second
LOGIT_TOLERANCE = 1e-3                 # validation reproduction: largest allowed |logit difference|
RESAMPLES = 10_000                     # paired bootstrap over images, percentile 95% interval, as for validation
COHORTS = ('aptos_test', 'idrid_primary', 'idrid_sensitivity')
BOOTSTRAP_MEASURES = ('qwk', 'accuracy', 'macro_f1', 'recall_0', 'recall_1', 'recall_2', 'recall_3', 'recall_4',
                      'mean_recall_134', 'referable_auc')
SOURCES = {
    'metrics': 'evaluate_v1.score_rows / metrics_from_confusion (five-class QWK, macro-F1, accuracy, macro precision '
               'and recall, zero_division 0), as for the v1 test and IDRiD results.',
    'auc': 'One-vs-rest ROC AUC from the softmax probabilities by the Mann-Whitney statistic with average ranks for '
           'ties (equal to sklearn.metrics.roc_auc_score); referable DR = grade 2 or higher, score P(2)+P(3)+P(4).',
    'bootstrap': 'Paired bootstrap over images (Efron & Tibshirani 1993), 10,000 resamples, numpy default_rng(42) per '
                 'cohort, percentile 95% interval; same procedure as the validation comparison of 12 Dec 2026.',
    'idrid': 'Cohorts, preprocessing and image reader of idrid_evaluate_v1.py (IDRiD: Porwal et al. 2018, '
             'doi:10.3390/data3030025).',
    'checkpoint_eval': 'https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html',
}


def clock(seconds):
    return ev.clock(seconds)


class Progress(ev.Progress):
    """evaluate_v1.Progress, refreshed every 30 s instead of 5 s (shorter job logs)."""

    def refresh(self):
        while not self.stop.wait(30):
            self.show()


def write_csv(path, rows):
    fields = list(rows[0])
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='raise', lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k: ('' if v is None else v) for k, v in row.items()})
    temporary = path.with_name(path.name + '.tmp')
    try:
        temporary.write_text(stream.getvalue(), encoding='utf-8', newline='')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


# ---------------------------------------------------------------- step 1: training runs and checkpoints
def class_counts(rows, key):
    counts = [0] * 5
    for row in rows:
        counts[int(row[key])] += 1
    return counts


def validate_history(label, config, history, summary, project):
    """Replays the v2 selection and stopping rules (train_v2.update_selection) on the saved history."""
    cfg = config['settings']; n = len(history)
    require(n == summary['epochs_completed'] and 0 < n <= cfg['epochs'], f'{label}: history length differs from the summary.')
    steps = len(t1.index_groups(summary['train_images'], 4, cfg['seed'], 0))
    validation_counts = class_counts(project['rows']['validation'], 'diagnosis')
    best = best_epoch = best_loss = loss_epoch = None; bad = 0
    for epoch, row in enumerate(history, 1):
        require(row['epoch'] == epoch and row['optimizer_steps'] == steps * epoch,
                f'{label}: missing or repeated epoch, or inconsistent optimizer step count.')
        val = row['validation']; again = ev.metrics_from_confusion(val['confusion_matrix'])
        require(again['support'] == validation_counts and val['samples'] == sum(validation_counts),
                f'{label}: validation counts differ from the split.')
        for key in ('qwk', 'macro_f1', 'accuracy', 'per_class_f1'):
            require(np.allclose(again[key], val[key], rtol=0, atol=1e-12), f'{label}: validation {key} differs from its confusion matrix.')
        loss = val['weighted_loss']
        require(math.isfinite(row['train_weighted_loss']) and math.isfinite(loss), f'{label}: nonfinite loss in the history.')
        if t1.is_better(val, best, cfg):
            best, best_epoch = val, epoch
        if best_loss is None or loss < best_loss - cfg['min_loss_delta']:
            best_loss, loss_epoch, bad = loss, epoch, 0
        else:
            bad += 1
        require(row['bad_epochs'] == bad and row['best_qwk_epoch_so_far'] == best_epoch and row['best_val_loss_so_far'] == best_loss,
                f'{label}: early-stopping record of epoch {epoch} differs from the rule.')
        require(bad < cfg['patience'] or epoch == n, f'{label}: training continued after the stopping rule fired.')
    stopped = bad >= cfg['patience']
    require((n == cfg['epochs'] or stopped) and summary['stopped_early'] == stopped, f'{label}: training is not complete.')
    require(summary['best_epoch'] == best_epoch and summary['best_validation_metrics'] == best and
            summary['best_loss_epoch'] == loss_epoch and summary['best_validation_loss'] == best_loss and
            summary['optimizer_steps'] == history[-1]['optimizer_steps'],
            f'{label}: the selected checkpoint does not follow the selection rule (highest QWK, macro-F1 tie-break).')


def verify_payload(info, payload, epoch, name):
    """The checkpoint belongs to this run, epoch, variant, boundary weight and selection record."""
    label, config, history, summary = info['label'], info['config'], info['history'], info['summary']
    signature = t1.fingerprint({'core': config['core_fingerprint'], 'variant': info['variant']})
    require(payload.get('version') == tv.VERSION and payload.get('kind') == 'train' and payload.get('signature') == signature
            and payload.get('variant') == info['variant'] and payload.get('boundary_weight') == tv.BOUNDARY_WEIGHT[info['method']]
            and payload.get('scheduler_name') == config['scheduler_name'] and payload.get('epoch_completed') == epoch
            and payload.get('global_step') == history[epoch - 1]['optimizer_steps'],
            f'{label}: {name} is not the matching training checkpoint (run, epoch, variant or boundary weight).')
    state = payload['selection_state']
    require(state['history'] == history[:epoch] and state['best_epoch'] == summary['best_epoch'] and
            state['best'] == summary['best_validation_metrics'] and state['best_checkpoint_file'] == summary['best_checkpoint'],
            f'{label}: the selection record in {name} differs from the training history.')


def load_model(info, device):
    require(d.sha256(info['best_path']) == info['best_sha256'], f'{info["label"]}: best checkpoint changed.')
    payload = torch.load(info['best_path'], map_location='cpu', weights_only=True)
    verify_payload(info, payload, info['epoch'], info['best_path'].name)
    state = payload['model']
    require(all(not v.is_floating_point() or bool(torch.isfinite(v).all()) for v in state.values()),
            f'{info["label"]}: nonfinite checkpoint tensor.')
    model = classifier.RegionalDRModel(info['variant'], pretrained=False, seed=info['config']['settings']['seed'])
    require(model.superpixel_method == info['method'], f'{info["label"]}: superpixel method differs.')
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    model.requires_grad_(False)
    require(not any(m.training for m in model.modules()) and not any(p.requires_grad for p in model.parameters()),
            f'{info["label"]}: model must be frozen and in eval mode.')
    return model, state


def check_run(root, label, spec, project, weights, codes, versions):
    run_name, variant, epoch, code_sha, synthetic = spec
    run = (root / TRAINING / run_name).resolve()
    require(run.parent == (root / TRAINING).resolve() and run.is_dir(), f'{label}: run folder not found: {run}')
    files = {k: run / f'training_{k}_v2.json' for k in ('config', 'history', 'summary')}
    for path in files.values():
        require(path.is_file(), f'{label}: {path.name} missing (unfinished run?).')
    config, history, summary = (ie.read_json(files[k]) for k in ('config', 'history', 'summary'))
    require(summary.get('status') == 'TRAINING_COMPLETE' and config.get('mode') == summary.get('mode') == 'train' and
            config.get('version') == summary.get('version') == tv.VERSION and
            config.get('variant') == summary.get('variant') == variant and
            config.get('scheduler_name') == summary.get('scheduler_name') == 'plateau',
            f'{label}: not a finished v2 {variant} training run with the plateau schedule.')
    require(config['settings'] == config['core']['settings'] and t1.fingerprint(config['core']) == config['core_fingerprint'],
            f'{label}: configuration fingerprint differs.')
    require(config['core']['data_sha256'] == project['source_sha256'], f'{label}: APTOS split/preprocessing records changed since training.')
    trained = dict(config['core']['code_sha256']); trained_v2 = trained.pop('train_v2.py', None)
    require(trained == codes, f'{label}: v1 model code changed since training.')
    require(trained_v2 == code_sha, f'{label}: train_v2.py of this run differs from the recorded version.')
    require(config['core']['versions'] == versions,
            f'{label}: library versions differ from training ({config["core"]["versions"]} vs {versions}); use the training environment.')
    method = classifier.ABLATIONS[variant][0]
    require(summary['boundary_weight'] == tv.BOUNDARY_WEIGHT[method], f'{label}: boundary weight differs.')
    real = weights.tolist()
    require(config['train_class_counts'] == class_counts(project['rows']['train'], 'diagnosis') and
            np.allclose(config['train_class_weights'], real, rtol=0, atol=0), f'{label}: real-image class weights differ.')
    record = config['core'].get('synthetic_training_images')
    n_train = len(project['rows']['train'])
    if synthetic is None:
        require(record is None and summary['train_images'] == n_train and not summary.get('synthetic_images'),
                f'{label}: expected a run without synthetic training images.')
    else:
        manifest, manifest_sha, images = synthetic
        require(record is not None and record['manifest'] == manifest and record['manifest_sha256'] == manifest_sha and
                record['images'] == images == summary['synthetic_images'] and summary['train_images'] == n_train + images and
                np.allclose(record['monitor_class_weights'], real, rtol=0, atol=0),
                f'{label}: synthetic manifest or monitor weights differ from the recorded Exp 2a run.')
    require(summary['validation_images'] == len(project['rows']['validation']) and summary['test_images_read'] == 0,
            f'{label}: unexpected split use during training.')
    validate_history(label, config, history, summary, project)
    require(summary['best_epoch'] == epoch and summary['best_checkpoint'] == f'best_epoch_{epoch:04d}.pt' and
            summary['last_checkpoint'] == 'last.pt', f'{label}: selected epoch {summary["best_epoch"]} differs from the recorded {epoch}.')
    best_path, last_path, npz_path = run / summary['best_checkpoint'], run / 'last.pt', run / f'validation_epoch_{epoch:04d}.npz'
    for path in (best_path, last_path, npz_path):
        require(path.is_file(), f'{label}: {path.name} missing.')
    info = {'label': label, 'run': run, 'variant': variant, 'method': method, 'epoch': epoch, 'config': config,
            'history': history, 'summary': summary, 'best_path': best_path, 'npz_path': npz_path,
            'trained_train_v2_sha256': trained_v2, 'synthetic': record}
    last = torch.load(last_path, map_location='cpu', weights_only=True)
    verify_payload(info, last, summary['epochs_completed'], 'last.pt')
    info['best_sha256'] = d.sha256(best_path)
    require(last['selection_state']['best_checkpoint_sha256'] == info['best_sha256'],
            f'{label}: best checkpoint differs from the hash recorded in last.pt.')
    del last
    model, state = load_model(info, torch.device('cpu'))   # strict load before any image is read
    info['parameters'] = sum(p.numel() for p in model.parameters())
    del model, state
    info['file_sha256'] = {p.name: d.sha256(p) for p in (*files.values(), best_path, last_path, npz_path)}
    return info


def load_runs(root, project, progress):
    weights, _ = classifier.training_class_weights(project['rows']['train'])   # real images only, as in training
    codes = {Path(m.__file__).name: d.sha256(Path(m.__file__)) for m in (*t1.MODULES, t1)}
    versions = ev.runtime_versions(); infos = {}
    for label, spec in MODELS.items():
        progress.reset(f'checking {label} records and checkpoints')
        infos[label] = check_run(root, label, spec, project, weights, codes, versions)
        i = infos[label]
        print(f'{label} | {i["variant"]} | {i["run"].name} | epoch {i["epoch"]} of {i["summary"]["epochs_completed"]} | '
              f'boundary weight {tv.BOUNDARY_WEIGHT[i["method"]]:g} | records, selection rule, strict load: PASS', flush=True)
    require(len({json.dumps(i['config']['settings'], sort_keys=True) for i in infos.values()}) == 1,
            'The runs differ in their training settings.')
    return weights, infos, codes, versions


# ---------------------------------------------------------------- step 1: IDRiD records and images
def load_idrid(root, progress):
    """idrid_evaluate_v1.load_external with one difference: the preprocessing records name the laptop folder
    (C:\\CP2\\IDRiD\\processed_384_v1), so the folder used here is the same relative folder in this project and every
    image is checked against its recorded SHA-256 instead of the folder name."""
    logs = root / 'environment/data_audit/idrid_preprocessing_v1/aligned_384_v1'
    images = root / 'IDRiD/processed_384_v1'
    final = root / 'environment/data_audit/idrid_final_cohort_v1/final_aptos_idrid_v1'
    sources = {}
    summary_path = logs / 'idrid_preprocessing_summary_v1.json'
    require(summary_path.is_file(), f'IDRiD records not found: {summary_path} (upload and unpack the IDRiD archive).')
    summary = ie.read_json(ie.checked_file(summary_path, ie.PREPROCESS_SHA, sources))
    require(summary['status'] == 'PREPROCESSING_FILE_CHECK_PASS' and summary['classification_primary'] == 502
            and summary['classification_sensitivity'] == 507 and summary['same_APTOS_RGB_function'] is True
            and summary['automatic_review_counts'] == {'MASK_FOREGROUND_OUTSIDE_RGB_CROP': 1},
            'Unexpected IDRiD preprocessing result/review scope.')
    state_path = logs / 'preprocessing_state_v1.json'
    state = ie.read_json(state_path)
    require(state['status'] == 'COMPLETE' and state['summary_sha256'] == ie.PREPROCESS_SHA and state['signature'] == summary['signature'],
            'IDRiD preprocessing is incomplete or changed.')
    sources[state_path] = d.sha256(state_path)
    final_summary = ie.read_json(ie.checked_file(final / 'idrid_final_cohort_summary_v1.json', ie.FINAL_COHORT_SHA, sources))
    require(summary['source_final_cohort_summary_sha256'] == ie.FINAL_COHORT_SHA, 'Wrong IDRiD final cohort source.')
    names = ('idrid_classification_primary_384_v1.csv', 'idrid_classification_sensitivity_384_v1.csv',
             'idrid_preprocessing_config_v1.json', 'idrid_preprocessing_files_v1.json', 'idrid_preprocessing_review_v1.csv')
    for name in names:
        ie.checked_file(logs / name, summary['output_sha256'][name], sources)
    config = ie.read_json(logs / names[2]); body = {k: v for k, v in config.items() if k != 'signature'}
    require(ie.canonical(body) == config['signature'] == summary['signature'], 'IDRiD preprocessing configuration fingerprint differs.')
    inventory = ie.read_json(logs / names[3])
    recorded = config['image_root']
    require(recorded == inventory['image_root'] and PureWindowsPath(recorded).parts[-2:] == ('IDRiD', 'processed_384_v1')
            and config['cohort_summary_sha256'] == ie.FINAL_COHORT_SHA, 'IDRiD preprocessing paths/cohort differ.')
    primary = d.read_csv(logs / names[0]); union = d.read_csv(logs / names[1])
    primary_keys = ie.validate_cohorts(primary, union)
    for name, processed in (('idrid_classification_primary_v1.csv', primary), ('idrid_classification_sensitivity_v1.csv', union)):
        path = ie.checked_file(final / name, final_summary['output_sha256'][name], sources)
        original = d.read_csv(path); lookup = {r['sample_key']: r for r in original}
        require(len(original) == len(lookup) == len(processed) and set(lookup) == {r['sample_key'] for r in processed},
                'Processed IDRiD cohort differs from the frozen original cohort.')
        for r in processed:
            require(all(r.get(k) == v for k, v in lookup[r['sample_key']].items()), 'IDRiD label/provenance fields changed.')
    issues = d.read_csv(logs / 'idrid_preprocessing_review_v1.csv')
    require(issues == [{'sample_key': 'segmentation/testing/IDRiD_61', 'mask_type': 'HE',
                        'issue': 'MASK_FOREGROUND_OUTSIDE_RGB_CROP', 'details': '48416'}], 'An unreviewed IDRiD preprocessing finding remains.')
    union = sorted(union, key=lambda r: r['sample_key'])
    progress.reset('verify 507 IDRiD image hashes (no decoding)', len(union))
    image_hashes = {}
    for r in union:
        expected = r['processed_rgb_sha256']
        require(inventory['image_files'].get(r['processed_rgb_path']) == expected, 'IDRiD image inventory/row hash mismatch.')
        path = ie.safe_path(images, r['processed_rgb_path'])
        require(path.is_file(), f'IDRiD image missing: {path} (upload and unpack the IDRiD archive).')
        ie.checked_file(path, expected, sources)
        image_hashes[r['processed_rgb_path']] = expected
        progress.done += 1
    return {'root': images, 'rows': union, 'primary_keys': primary_keys, 'sources': sources,
            'recorded_image_root': recorded, 'pillow_at_preprocessing': config['pillow'],
            'images_fingerprint': ie.canonical(image_hashes)}


# ---------------------------------------------------------------- steps 2-4: model outputs
def reproduce_validation(info, model, state, project, weights, device, workers, progress):
    """train_v2.evaluate (the validation pass of training) with the selected checkpoint; compared with the logits
    saved during training for that epoch."""
    label, epoch = info['label'], info['epoch']; cfg = info['config']['settings']
    val = d.AptosDataset(project, 'validation', seed=cfg['seed'], verify_file_hash=True)
    require(val.augment is None and val.rows == project['rows']['validation'], 'Validation dataset changed or augmented.')
    progress.reset(f'VALIDATION REPRODUCTION {label} (epoch {epoch})', len(val))
    with tv.worker_feed(val, model.superpixel_method, tv.validation_batches(len(val), cfg['batch_size']), workers):
        metrics, out = tv.evaluate(model, val, weights, cfg['batch_size'], device, progress)
    t1.assert_tree_equal(model.state_dict(), state)
    with np.load(info['npz_path'], allow_pickle=False) as saved_file:
        saved = {k: saved_file[k] for k in ('id_codes', 'labels', 'predictions', 'logits')}
    require(saved['id_codes'].tolist() == out['id_codes'].tolist() == [r['id_code'] for r in val.rows] and
            np.array_equal(saved['labels'], out['labels']), f'{label}: validation IDs/labels differ from the saved file.')
    difference = np.abs(saved['logits'] - out['logits'])
    worst = float(difference.max())
    changed = np.flatnonzero(saved['predictions'] != out['predictions'])
    ordered = np.sort(saved['logits'], axis=1); margins = ordered[:, -1] - ordered[:, -2]
    history = info['history'][epoch - 1]['validation']
    record = {'model': label, 'epoch': epoch, 'images': len(val), 'max_abs_logit_difference': worst,
              'mean_abs_logit_difference': float(difference.mean()), 'changed_predictions': int(changed.size),
              'confusion_identical': metrics['confusion_matrix'] == history['confusion_matrix'],
              'qwk_training': history['qwk'], 'qwk_reproduced': metrics['qwk'],
              'accuracy_training': history['accuracy'], 'accuracy_reproduced': metrics['accuracy'],
              'macro_f1_training': history['macro_f1'], 'macro_f1_reproduced': metrics['macro_f1'],
              'weighted_loss_training': history['weighted_loss'], 'weighted_loss_reproduced': metrics['weighted_loss'],
              'tolerance': LOGIT_TOLERANCE}
    passed = worst <= LOGIT_TOLERANCE and bool(np.all(margins[changed] <= 2 * LOGIT_TOLERANCE))
    record['result'] = 'PASS' if passed else 'FAIL'
    print(f'VALIDATION REPRODUCTION | {label} | epoch {epoch} | {len(val)} images | max |logit difference| {worst:.2e} | '
          f'changed predictions {changed.size} | QWK {metrics["qwk"]:.4f} (training {history["qwk"]:.4f}) | {record["result"]}', flush=True)
    require(passed, f'{label}: validation reproduction FAILED (max |logit difference| {worst:.3g} > {LOGIT_TOLERANCE:g}, or a '
                    f'changed prediction that was not a near tie). The checkpoint or code path does not reproduce training; '
                    f'no test image was read.')
    return record, out


def predict(model, state, dataset, label_of, batch_size, device, workers, progress, stage):
    """Logits of every image of `dataset` in its row order; batches as in the validation pass of training."""
    progress.reset(stage, len(dataset))
    batches = tv.validation_batches(len(dataset), batch_size)
    ids, labels, logits = [], [], []
    model.eval()
    with tv.worker_feed(dataset, model.superpixel_method, batches, workers), torch.no_grad():
        for indices in batches:
            batch = tv.prepare_microbatch(dataset, indices, model.superpixel_method, device)
            rows = [dataset.rows[i] for i in indices]
            require(batch['ids'] == [r['id_code'] for r in rows] and batch['labels'].tolist() == [label_of(r) for r in rows],
                    'Batch order or labels changed.')
            values = model(batch['cnn'], batch['maps'], segmentation_method=model.superpixel_method)['logits']
            values = values.detach().double().cpu().numpy()
            require(values.shape == (len(indices), 5) and np.isfinite(values).all(), 'Invalid logits.')
            ids.extend(batch['ids']); labels.extend(batch['labels'].tolist()); logits.append(values)
            progress.done += len(indices)
            del batch
    t1.assert_tree_equal(model.state_dict(), state)
    require(all(p.grad is None for p in model.parameters()), 'Unexpected gradients.')
    return {'ids': ids, 'labels': np.asarray(labels, dtype=np.int64), 'logits': np.concatenate(logits)}


# ---------------------------------------------------------------- step 5: measures
def auc(scores, positive):
    """ROC AUC by the Mann-Whitney statistic with average ranks for ties; None if one class is absent."""
    scores = np.asarray(scores, dtype=np.float64); positive = np.asarray(positive, dtype=bool)
    n_pos = int(positive.sum()); n_neg = positive.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind='mergesort'); ordered = scores[order]
    first = np.r_[True, ordered[1:] != ordered[:-1]]
    starts = np.flatnonzero(first); ends = np.r_[starts[1:], ordered.size]
    ranks = np.empty(ordered.size); ranks[order] = ((starts + ends + 1) / 2.0)[np.cumsum(first) - 1]
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def score(labels, logits, weights):
    """evaluate_v1.score_rows plus AUCs, referable DR (grade >= 2) and the mean recall of grades 1, 3 and 4."""
    metrics, probabilities, predictions = ev.score_rows([{'label': int(y), 'logits': z} for y, z in zip(labels, logits)], weights)
    m = dict(metrics)
    recall = np.asarray(m['per_class_recall'])
    m['mean_recall_134'] = float(recall[[1, 3, 4]].mean())
    m['per_class_auc'] = [auc(probabilities[:, k], labels == k) for k in range(5)]
    m['macro_auc'] = None if None in m['per_class_auc'] else float(np.mean(m['per_class_auc']))
    truth, called = labels >= 2, predictions >= 2
    m['referable_auc'] = auc(probabilities[:, 2:].sum(1), truth)
    tp, fn = int((truth & called).sum()), int((truth & ~called).sum())
    tn, fp = int((~truth & ~called).sum()), int((~truth & called).sum())
    m['referable_sensitivity'] = tp / (tp + fn) if tp + fn else None
    m['referable_specificity'] = tn / (tn + fp) if tn + fp else None
    m['predicted_counts'] = np.bincount(predictions, minlength=5).tolist()
    return m, probabilities, predictions


DISTANCE = (np.arange(5)[:, None] - np.arange(5)[None, :]) ** 2 / 16.


def quick_measures(labels, predictions, referable_scores):
    """The bootstrap measures of one sample (same formulas as train_v1.metrics_from_confusion; checked against it)."""
    cm = np.bincount(labels * 5 + predictions, minlength=25).reshape(5, 5).astype(np.float64)
    n = cm.sum(); true, pred = cm.sum(1), cm.sum(0); diagonal = np.diag(cm)
    denominator = float((DISTANCE * np.outer(true, pred) / n).sum())
    qwk = 1 - float((DISTANCE * cm).sum()) / denominator if denominator > 0 else np.nan
    f1 = np.divide(2 * diagonal, true + pred, out=np.zeros(5), where=(true + pred) > 0)
    recall = np.divide(diagonal, true, out=np.full(5, np.nan), where=true > 0)
    referable = auc(referable_scores, labels >= 2)
    return np.array([qwk, diagonal.sum() / n, f1.mean(), *recall, recall[[1, 3, 4]].mean(),
                     np.nan if referable is None else referable])


def paired_bootstrap(labels, a, b):
    """a, b: (predictions, referable scores) of the two models on the same images in the same order."""
    point_a, point_b = quick_measures(labels, *a), quick_measures(labels, *b)
    rng = np.random.default_rng(SEED); n = labels.size
    deltas = np.empty((RESAMPLES, len(BOOTSTRAP_MEASURES)))
    for k in range(RESAMPLES):
        i = rng.integers(0, n, n)
        deltas[k] = quick_measures(labels[i], a[0][i], a[1][i]) - quick_measures(labels[i], b[0][i], b[1][i])
    rows = []
    for j, name in enumerate(BOOTSTRAP_MEASURES):
        finite = deltas[np.isfinite(deltas[:, j]), j]
        low, high = (np.percentile(finite, [2.5, 97.5]) if finite.size else (np.nan, np.nan))
        rows.append({'measure': name, 'value_a': float(point_a[j]), 'value_b': float(point_b[j]),
                     'difference': float(point_a[j] - point_b[j]), 'ci95_low': float(low), 'ci95_high': float(high),
                     'resamples_used': int(finite.size)})
    return rows


def check_quick_measures(labels, predictions, probabilities, metrics):
    """The bootstrap formulas give the evaluate_v1 values on the full cohort (grades with images only)."""
    q = quick_measures(labels, predictions, probabilities[:, 2:].sum(1))
    reference = np.asarray([metrics['qwk'], metrics['accuracy'], metrics['macro_f1'], *metrics['per_class_recall'],
                            metrics['mean_recall_134'], metrics['referable_auc']], dtype=np.float64)
    present = np.asarray(metrics['support']) > 0
    keep = np.r_[True, True, True, present, present[[1, 3, 4]].all(), True]
    require(np.allclose(q[keep], reference[keep], rtol=0, atol=1e-12, equal_nan=True),
            'Bootstrap measures differ from the evaluate_v1 metric code.')


# ---------------------------------------------------------------- step 5: tables
def result_tables(predictions, idrid, weights, infos):
    """Scores every model on every cohort from the saved logits; returns the result dict and the table rows."""
    results, table, per_class, confusion, partitions, prediction_rows, arrays = {}, [], [], [], [], [], {}
    primary = idrid['primary_keys']; split_of = {r['sample_key']: r['official_split'] for r in idrid['rows']}
    for label in MODELS:
        results[label] = {}
        test, external = predictions['aptos_test'][label], predictions['idrid'][label]
        mask = np.asarray([k in primary for k in external['ids']])
        cohorts = {'aptos_test': (test, np.ones(len(test['ids']), dtype=bool)),
                   'idrid_primary': (external, mask), 'idrid_sensitivity': (external, np.ones(mask.size, dtype=bool))}
        for cohort, (source, keep) in cohorts.items():
            y, z = source['labels'][keep], source['logits'][keep]
            ids = [k for k, kept in zip(source['ids'], keep) if kept]
            m, probabilities, predicted = score(y, z, weights)
            check_quick_measures(y, predicted, probabilities, m)
            results[label][cohort] = m; arrays[(label, cohort)] = (ids, y, predicted, probabilities[:, 2:].sum(1))
            table.append({'model': label, 'variant': infos[label]['variant'], 'epoch': infos[label]['epoch'], 'cohort': cohort,
                          'samples': m['samples'], **{k: m[k] for k in (*ev.METRICS, 'mean_recall_134', 'weighted_loss',
                          'macro_auc', 'referable_auc', 'referable_sensitivity', 'referable_specificity')},
                          **{f'predicted_{g}': m['predicted_counts'][g] for g in range(5)}})
            for g in range(5):
                per_class.append({'model': label, 'cohort': cohort, 'grade': g, 'support': m['support'][g],
                                  'predicted': m['predicted_counts'][g], 'precision': m['per_class_precision'][g],
                                  'recall': m['per_class_recall'][g], 'f1': m['per_class_f1'][g], 'auc': m['per_class_auc'][g]})
                confusion.append({'model': label, 'cohort': cohort, 'true_grade': g,
                                  **{f'predicted_{j}': m['confusion_matrix'][g][j] for j in range(5)}})
            if cohort != 'aptos_test':
                results[label][cohort]['official_partition_metrics'] = {}
                for part in ('training', 'testing'):
                    inside = np.asarray([split_of[k] == part for k in ids])
                    sm, _, _ = score(y[inside], z[inside], weights)
                    results[label][cohort]['official_partition_metrics'][part] = {k: sm[k] for k in ('samples', *ev.METRICS)}
                    partitions.append({'model': label, 'cohort': cohort, 'official_partition': part, 'samples': sm['samples'],
                                       **{k: sm[k] for k in ev.METRICS}})
        for dataset, source in (('aptos_test', test), ('idrid', external)):
            _, probabilities, predicted = score(source['labels'], source['logits'], weights)
            for k, (key, y) in enumerate(zip(source['ids'], source['labels'])):
                prediction_rows.append({'model': label, 'dataset': dataset, 'image_id': key, 'label': int(y),
                                        'official_split': split_of.get(key) if dataset == 'idrid' else None,
                                        'in_primary': (key in primary) if dataset == 'idrid' else None,
                                        'predicted': int(predicted[k]),
                                        **{f'logit_{c}': float(source['logits'][k, c]) for c in range(5)},
                                        **{f'probability_{c}': float(probabilities[k, c]) for c in range(5)}})
    return results, table, per_class, confusion, partitions, prediction_rows, arrays


def counts_check(results, project, idrid):
    test_counts = class_counts(project['rows']['test'], 'diagnosis')
    primary_rows = [r for r in idrid['rows'] if r['sample_key'] in idrid['primary_keys']]
    expected = {'aptos_test': test_counts, 'idrid_primary': class_counts(primary_rows, 'dr_grade'),
                'idrid_sensitivity': class_counts(idrid['rows'], 'dr_grade')}
    for label in MODELS:
        for cohort, counts in expected.items():
            m = results[label][cohort]
            require(m['support'] == counts and m['samples'] == sum(counts), f'{label} {cohort}: incomplete scoring cohort.')
    return expected


def fmt(value, digits=3):
    return '  -  ' if value is None or (isinstance(value, float) and not math.isfinite(value)) else f'{value:.{digits}f}'


def print_results(results, bootstrap, expected):
    print('\nRESULTS (accuracy | QWK | macro-F1 | mean recall of grades 1, 3, 4)', flush=True)
    names = {'aptos_test': 'APTOS test', 'idrid_primary': 'IDRiD primary', 'idrid_sensitivity': 'IDRiD sensitivity'}
    for cohort in COHORTS:
        print(f'  {names[cohort]} ({sum(expected[cohort])} images, per grade {expected[cohort]})')
        for label in MODELS:
            m = results[label][cohort]
            print(f'    {label:9s} {fmt(m["accuracy"])} | {fmt(m["qwk"], 4)} | {fmt(m["macro_f1"])} | {fmt(m["mean_recall_134"])} | '
                  f'recall per grade {" / ".join(fmt(r) for r in m["per_class_recall"])} | predicted {m["predicted_counts"]}')
    a, b = CONTRAST
    print(f'\nPAIRED BOOTSTRAP {a} minus {b} ({RESAMPLES:,} resamples, 95% interval)')
    for row in bootstrap:
        if row['measure'] in ('qwk', 'accuracy', 'macro_f1', 'recall_1', 'mean_recall_134', 'referable_auc'):
            print(f'  {names[row["cohort"]]:17s} {row["measure"]:16s} {row["difference"]:+.4f} '
                  f'[{row["ci95_low"]:+.4f}, {row["ci95_high"]:+.4f}]')


def archive(output):
    target = output.parent / f'{output.name}_results.tar'
    temporary = target.with_name(target.name + '.tmp')
    try:
        with tarfile.open(temporary, 'w') as tar:
            tar.add(output, arcname=output.name)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=PROJECT_ROOT, help='project root (default: folder above v2/)')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--map-workers', type=int, default=None,
                        help='worker processes for the boundary map and superpixels (default: CPUs - 1, at most 8; '
                             '0 = in this process). Does not change results.')
    parser.add_argument('--check-only', action='store_true', help='step 1 only (no image decoded, no model output)')
    args = parser.parse_args(); output = None
    try:
        require(args.device != 'cuda' or torch.cuda.is_available(), 'CUDA unavailable.')
        device = torch.device('cuda' if args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available()) else 'cpu')
        workers = tv.default_workers() if args.map_workers is None else args.map_workers
        require(0 <= workers <= 64, 'Invalid --map-workers (0-64).')
        torch.set_num_threads(min(4, torch.get_num_threads()))
        t1.seed_runtime(SEED)   # deterministic kernels and no TF32, as in training
        root = args.root.resolve()
        with Progress() as progress:
            # Step 1
            project = d.load_project(root)
            weights, infos, codes, versions = load_runs(root, project, progress)
            idrid = load_idrid(root, progress)
            images = sum(1 for p in idrid['sources'] if p.suffix == '.png')
            print(f'IDRiD | {images} images ({len(idrid["primary_keys"])} in the primary cohort) and {len(idrid["sources"]) - images} '
                  f'cohort/preprocessing records match their SHA-256: PASS (no image decoded) | '
                  f'Pillow now {PIL.__version__}, at preprocessing {idrid["pillow_at_preprocessing"]}', flush=True)
            if args.check_only:
                print('\nCHECK ONLY: PASS | no image decoded, no model output computed, nothing written')
                return 0
            output = root / OUTPUT / ('run_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:6])
            output.mkdir(parents=True, exist_ok=False)
            batch_size = next(iter(infos.values()))['config']['settings']['batch_size']
            identity = {
                'version': VERSION, 'command': sys.argv, 'device': str(device),
                'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                'map_workers': workers, 'cpus': len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count(),
                'batch_size': batch_size, 'seed': SEED, 'logit_tolerance': LOGIT_TOLERANCE, 'bootstrap_resamples': RESAMPLES,
                'contrast': list(CONTRAST), 'versions': versions, 'python_executable': sys.executable, 'pillow': PIL.__version__,
                'platform': platform.platform(), 'code_sha256': {**codes, 'train_v2.py': d.sha256(Path(tv.__file__)),
                'evaluate_v2.py': d.sha256(Path(__file__)), 'evaluate_v1.py': d.sha256(Path(ev.__file__)),
                'idrid_evaluate_v1.py': d.sha256(Path(ie.__file__))}, 'aptos_data_sha256': project['source_sha256'],
                'models': {label: {'run': i['run'].name, 'variant': i['variant'], 'superpixel_method': i['method'],
                                   'boundary_weight': tv.BOUNDARY_WEIGHT[i['method']], 'selected_epoch': i['epoch'],
                                   'epochs_completed': i['summary']['epochs_completed'], 'best_checkpoint_sha256': i['best_sha256'],
                                   'train_v2_sha256_at_training': i['trained_train_v2_sha256'], 'core_fingerprint': i['config']['core_fingerprint'],
                                   'synthetic_manifest': None if i['synthetic'] is None else
                                   {k: i['synthetic'][k] for k in ('manifest', 'manifest_sha256', 'images', 'counts_by_grade')},
                                   'parameters': i['parameters'], 'file_sha256': i['file_sha256']} for label, i in infos.items()},
                'idrid': {'image_folder': 'IDRiD/processed_384_v1 (relative to the project root)',
                          'image_folder_at_preprocessing': idrid['recorded_image_root'],
                          'pillow_at_preprocessing': idrid['pillow_at_preprocessing'], 'images': len(idrid['rows']),
                          'primary': len(idrid['primary_keys']), 'images_fingerprint': idrid['images_fingerprint'],
                          'record_sha256': {str(p.relative_to(root)).replace('\\', '/'): h for p, h in idrid['sources'].items()
                                            if p.suffix != '.png'}},
                'sources': SOURCES}
            ev.write_json(output / 'evaluation_config_v2.json', identity)
            weights_device = weights.to(device); weights_np = weights.numpy().astype(np.float64)
            models = {label: load_model(info, device) for label, info in infos.items()}
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)

            # Step 2
            reproduction, predictions = [], {'aptos_validation': {}, 'aptos_test': {}, 'idrid': {}}
            for label, info in infos.items():
                record, out = reproduce_validation(info, *models[label], project, weights_device, device, workers, progress)
                reproduction.append(record)
                predictions['aptos_validation'][label] = {'ids': out['id_codes'].tolist(), 'labels': out['labels'], 'logits': out['logits']}
            write_csv(output / 'validation_reproduction_v2.csv', reproduction)

            # Step 3
            test = d.AptosDataset(project, 'test', seed=SEED, verify_file_hash=True)
            require(test.augment is None and test.rows == project['rows']['test'], 'Test dataset changed or augmented.')
            for label in MODELS:
                predictions['aptos_test'][label] = predict(*models[label], test, lambda r: int(r['diagnosis']), batch_size,
                                                           device, workers, progress, f'APTOS TEST {label}')
                print(f'APTOS TEST | {label} | {len(test)} images predicted', flush=True)

            # Step 4
            external = ie.ExternalDataset({'root': idrid['root'], 'rows': [dict(r, id_code=r['sample_key']) for r in idrid['rows']]})
            for label in MODELS:
                predictions['idrid'][label] = predict(*models[label], external, lambda r: int(r['dr_grade']), batch_size,
                                                      device, workers, progress, f'IDRiD {label}')
                print(f'IDRiD | {label} | {len(external)} images predicted', flush=True)
            peak = ({'allocated_mib': torch.cuda.max_memory_allocated(device) / 2**20,
                     'reserved_mib': torch.cuda.max_memory_reserved(device) / 2**20} if device.type == 'cuda' else None)

            # Step 5
            progress.reset('measures, paired bootstrap and tables')
            results, table, per_class, confusion, partitions, prediction_rows, arrays = result_tables(predictions, idrid, weights_np, infos)
            expected = counts_check(results, project, idrid)
            validation_rows = []
            for label in MODELS:
                source = predictions['aptos_validation'][label]
                _, probabilities, predicted = score(source['labels'], source['logits'], weights_np)
                for k, (key, y) in enumerate(zip(source['ids'], source['labels'])):
                    validation_rows.append({'model': label, 'dataset': 'aptos_validation', 'image_id': key, 'label': int(y),
                                            'official_split': None, 'in_primary': None, 'predicted': int(predicted[k]),
                                            **{f'logit_{c}': float(source['logits'][k, c]) for c in range(5)},
                                            **{f'probability_{c}': float(probabilities[k, c]) for c in range(5)}})
            bootstrap = []
            a, b = CONTRAST
            for cohort in COHORTS:
                ids_a, y_a, pred_a, ref_a = arrays[(a, cohort)]; ids_b, y_b, pred_b, ref_b = arrays[(b, cohort)]
                require(ids_a == ids_b and np.array_equal(y_a, y_b), f'{cohort}: the two models were scored on different images.')
                for row in paired_bootstrap(y_a, (pred_a, ref_a), (pred_b, ref_b)):
                    bootstrap.append({'contrast': f'{a} minus {b}', 'cohort': cohort, **row, 'resamples': RESAMPLES,
                                      'seed': SEED, 'unit': 'image'})
            # Inputs unchanged during the run (IDRiD images and records, checkpoints, saved validation files).
            for path, expected_sha in idrid['sources'].items():
                require(d.sha256(path) == expected_sha, f'Input changed during the evaluation: {path}')
            for info in infos.values():
                for name, expected_sha in info['file_sha256'].items():
                    require(d.sha256(info['run'] / name) == expected_sha, f'Training file changed during the evaluation: {info["run"] / name}')
            write_csv(output / 'metrics_v2.csv', table)
            write_csv(output / 'per_class_v2.csv', per_class)
            write_csv(output / 'confusion_v2.csv', confusion)
            write_csv(output / 'idrid_official_partition_metrics_v2.csv', partitions)
            write_csv(output / 'bootstrap_v2.csv', bootstrap)
            write_csv(output / 'predictions_v2.csv', validation_rows + prediction_rows)
            artifacts = {p.name: d.sha256(p) for p in sorted(output.glob('*')) if p.is_file()}
            summary = {'status': 'EVALUATION_COMPLETE', 'version': VERSION,
                       'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                       'models': list(MODELS), 'cohort_counts': expected,
                       'validation_reproduction': reproduction, 'results': results, 'bootstrap': bootstrap,
                       'images_predicted_per_model': {'aptos_validation': len(project['rows']['validation']),
                                                      'aptos_test': len(project['rows']['test']), 'idrid': len(idrid['rows'])},
                       'cuda_peak_memory': peak, 'elapsed_seconds': time.perf_counter() - STARTED, 'artifacts_sha256': artifacts,
                       'notes': ['Checkpoints were chosen on validation QWK during training; nothing here selects or tunes.',
                                 'IDRiD keeps the v1 preprocessing and cohorts (dark side bands not removed), so v1 and v2 '
                                 'IDRiD results are comparable.',
                                 'Weighted loss uses the real-image APTOS training class weights (diagnostic only).',
                                 'Bootstrap intervals are paired over images; APTOS test has one duplicate pair (523 groups).']}
            ev.write_json(output / 'evaluation_summary_v2.json', summary)
            print_results(results, bootstrap, expected)
            target = archive(output)
        print(f'\nEVALUATION COMPLETE | {len(MODELS)} models | validation reproduction PASS for all | '
              f'elapsed {clock(time.perf_counter() - STARTED)}')
        print(f'Saved: {output}\nDownload: {target} ({target.stat().st_size / 2**20:.1f} MB)')
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        message = f'{type(exc).__name__}: {exc}'
        print(f'\nEVALUATION STOPPED | {message}', flush=True)
        if output is not None and output.is_dir():
            ev.write_json(output / 'evaluation_status_v2.json', {'status': 'STOPPED', 'error': message})
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
