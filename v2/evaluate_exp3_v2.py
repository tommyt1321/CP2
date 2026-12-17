r"""CP2 v2, Exp 3: the oversampling control (Exp3_A3) against Exp1_A3 and Exp2a_A3 (added 17 Dec 2026).

In ~/CP2 (on SACF through v2/hpc/evaluate_exp3.sbatch), after the Exp 3 training run has finished:
    python v2/evaluate_exp3_v2.py                 # steps 1-5
    python v2/evaluate_exp3_v2.py --check-only    # step 1 only: no image decoded, no model output computed
    python v2/evaluate_exp3_v2.py --run run_...   # name the Exp 3 run if more than one finished Exp 3 run exists

Exp1_A3 and Exp2a_A3 are not run again. Their outputs come from the accepted v2 evaluation (evaluate_v2.py,
run_20261216_155246_9f5707, summary SHA-256 fixed below) and from their training runs, all hash-checked; only Exp3_A3
is evaluated here, with the same code (evaluate_v2.py, whose hash must equal the one recorded in that evaluation),
images, cohorts, batch size, library versions and GPU type.

 1. Inputs. The Exp 3 run: finished, plateau, A3, settings equal to Exp 1 A3, the copied rows rebuilt from the
    project records (IDs, labels, hashes), training class counts and weights equal to Exp 2a's, real-only monitor
    weights, selection rule replayed, strict load; the accepted v2 evaluation and the files of the two reference runs;
    the IDRiD records and 507 processed images (bytes hashed, nothing decoded).
 2. Validation reproduction of Exp3_A3 (as in evaluate_v2.py): live logits vs the training npz, within 1e-3.
 3. APTOS test (524 images) and 4. IDRiD (507-image union) for Exp3_A3, as in evaluate_v2.py.
 5. Measures for the three models on validation, test, IDRiD primary and IDRiD sensitivity; paired bootstraps
    (10,000 resamples, seed 42, the evaluate_v2.py procedure) for Exp3_A3 - Exp1_A3, Exp2a_A3 - Exp3_A3 and
    Exp2a_A3 - Exp1_A3; the two conditions of the rule fixed on 4 Dec 2026 on validation; tables; one archive.

Validation outputs of all three models are the logits saved during training for the selected epoch (the values the
checkpoints were selected on), as in the 12 Dec 2026 Exp 2a comparison. Before anything new is computed, the
script recomputes the accepted evaluation's test/IDRiD measures and Exp2a_A3 - Exp1_A3 bootstrap from its saved
logits and requires equality, so the new numbers come from the same procedure. Nothing here trains, tunes, picks a
checkpoint or fits a threshold.
"""
from __future__ import annotations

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
import os
import platform
import time
from uuid import uuid4

STARTED = time.perf_counter()
if __name__ == '__main__':
    print('Loading evaluation libraries...', flush=True)
import numpy as np
import PIL
import torch
import evaluate_v2 as e2       # v2 evaluation code, imported unchanged
import oversample_v2 as ov     # Exp 3 copied rows (rebuilt here to check the run record)

tv, t1, d, classifier, require, ev, ie = e2.tv, e2.t1, e2.d, e2.classifier, e2.require, e2.ev, e2.ie

REFERENCE = 'environment/data_audit/evaluation_v2/run_20261216_155246_9f5707'
REFERENCE_SUMMARY_SHA = '7c8d186f0c891263e52da305a74f420c02fb5dcbd72a9955c3ff93c4ae0d420e'
OVERSAMPLE_CODE = '2f06baf296595808cd90c210e6ed10245b3ef6b6a2387e71172f47a7ad80efc3'   # oversample_v2.py, 17 Dec
SAME_COUNTS_AS_EXP2A = True      # Exp 3 must train on the per-grade counts (and so the class weights) of Exp 2a
LABEL = 'Exp3_A3'
REFERENCE_LABELS = ('Exp1_A3', 'Exp2a_A3')
LABELS = ('Exp1_A3', 'Exp2a_A3', LABEL)
CONTRASTS = (('Exp3_A3', 'Exp1_A3'), ('Exp2a_A3', 'Exp3_A3'), ('Exp2a_A3', 'Exp1_A3'))
COHORTS = ('aptos_validation', *e2.COHORTS)
QWK_MARGIN = -0.02               # rule of 4 Dec 2026: lower bound of the paired 95% CI of the QWK difference
OUTPUT = e2.OUTPUT
RULE = ('Fixed 4 Dec 2026 (v2 decisions evidence pack, section 5), validation only, paired bootstrap over the 527 '
        'validation images: condition 1 = the 95% CI of the difference in mean recall of grades 1, 3 and 4 lies above 0; '
        'condition 2 = the lower bound of the 95% CI of the QWK difference is at least -0.02. A setting "helps" if both '
        'hold; if the chosen synthesis setting does not beat the oversampling control, the report claims only "more '
        'minority examples".')


# ---------------------------------------------------------------- step 1: the Exp 3 run
def find_run(root, name):
    folder = root / e2.TRAINING
    if name is not None:
        run = (folder / name).resolve()
        require(run.parent == folder.resolve() and run.is_dir(), f'Exp 3 run folder not found: {run}')
        return run
    finished, unfinished = [], []
    for run in sorted(folder.glob('run_*')):
        path = run / 'training_config_v2.json'
        if not path.is_file():
            continue
        config = ie.read_json(path)
        if config.get('mode') != 'train' or 'oversampled_training_images' not in config:
            continue
        (finished if (run / 'training_summary_v2.json').is_file() else unfinished).append(run)
    require(finished, f'No finished Exp 3 training run in {e2.TRAINING}' +
            (f' ({len(unfinished)} unfinished: {", ".join(r.name for r in unfinished)}).' if unfinished else '.'))
    require(len(finished) == 1, f'{len(finished)} finished Exp 3 runs ({", ".join(r.name for r in finished)}); name one with --run.')
    return finished[0]


def check_exp3(run, project, weights, codes, versions, reference):
    """evaluate_v2.check_run for the Exp 3 run, with the copied rows instead of a synthetic manifest."""
    label = LABEL
    files = {k: run / f'training_{k}_v2.json' for k in ('config', 'history', 'summary')}
    for path in files.values():
        require(path.is_file(), f'{label}: {path.name} missing (unfinished run?).')
    config, history, summary = (ie.read_json(files[k]) for k in ('config', 'history', 'summary'))
    require('oversampled_training_images' in config.get('core', {}), f'{label}: {run.name} is not an Exp 3 run (no copied-row record).')
    require(summary.get('status') == 'TRAINING_COMPLETE' and config.get('mode') == summary.get('mode') == 'train' and
            config.get('version') == summary.get('version') == tv.VERSION and
            config.get('variant') == summary.get('variant') == 'A3' and
            config.get('scheduler_name') == summary.get('scheduler_name') == 'plateau',
            f'{label}: not a finished v2 A3 training run with the plateau schedule.')
    require(config['settings'] == config['core']['settings'] and t1.fingerprint(config['core']) == config['core_fingerprint'],
            f'{label}: configuration fingerprint differs.')
    require(config['settings'] == reference['settings'],
            f'{label}: training settings differ from the Exp 1 A3 and Exp 2a A3 runs.')
    require(config['core']['data_sha256'] == project['source_sha256'], f'{label}: APTOS split/preprocessing records changed since training.')
    trained = dict(config['core']['code_sha256'])
    trained_v2, trained_ov = trained.pop('train_v2.py', None), trained.pop('oversample_v2.py', None)
    require(trained == codes, f'{label}: v1 model code changed since training.')
    require(trained_v2 == e2.EXP2_CODE, f'{label}: train_v2.py of this run differs from the Exp 2a version.')
    require(trained_ov == OVERSAMPLE_CODE, f'{label}: oversample_v2.py of this run differs from the recorded version.')
    require(config['core']['versions'] == versions,
            f'{label}: library versions differ from training ({config["core"]["versions"]} vs {versions}); use the training environment.')
    method = classifier.ABLATIONS['A3'][0]
    require(summary['boundary_weight'] == tv.BOUNDARY_WEIGHT[method], f'{label}: boundary weight differs.')
    real = weights.tolist()
    real_rows = project['rows']['train']
    require(config['train_class_counts'] == e2.class_counts(real_rows, 'diagnosis') and
            np.allclose(config['train_class_weights'], real, rtol=0, atol=0), f'{label}: real-image class weights differ.')
    # The copied rows, rebuilt from the project records.
    record = config['core'].get('oversampled_training_images')
    require(record is not None and record == config.get('oversampled_training_images') == summary.get('oversampled_training_images'),
            f'{label}: the copied-row record is missing or differs between the run files.')
    require(config['core'].get('synthetic_training_images') is None and not summary.get('synthetic_images'),
            f'{label}: an Exp 3 run must not hold synthetic images.')
    rows = ov.copied_rows(project)
    combined, counts = classifier.training_class_weights(real_rows + rows)
    expected = {'rule': ov.RULE, 'grades': [int(g) for g in ov.GRADES], 'copies': len(rows), 'id_suffix': ov.SUFFIX,
                'counts_by_grade': [sum(r['diagnosis'] == str(g) for r in rows) for g in range(5)],
                'images_sha256': ov.fingerprint([[r['id_code'], r['original_id'], r['output_sha256']] for r in rows]),
                'train_class_counts': counts.tolist(), 'train_class_weights': combined.tolist(),
                'monitor_class_weights': real, 'code': {'oversample_v2.py': OVERSAMPLE_CODE}}
    for key, value in expected.items():
        require(record.get(key) == value, f'{label}: copied-row record differs from the project records ({key}).')
    require(set(record) == set(expected), f'{label}: unexpected fields in the copied-row record.')
    if SAME_COUNTS_AS_EXP2A:
        require(record['train_class_counts'] == reference['exp2a_counts'] and record['train_class_weights'] == reference['exp2a_weights'],
                f'{label}: training class counts/weights differ from Exp 2a ({record["train_class_counts"]} vs {reference["exp2a_counts"]}).')
    require(summary['train_images'] == len(real_rows) + len(rows) and summary.get('oversampled_copies') == len(rows),
            f'{label}: training image count differs from real + copied rows.')
    require(summary['validation_images'] == len(project['rows']['validation']) and summary['test_images_read'] == 0,
            f'{label}: unexpected split use during training.')
    e2.validate_history(label, config, history, summary, project)
    epoch = summary['best_epoch']
    require(summary['best_checkpoint'] == f'best_epoch_{epoch:04d}.pt' and summary['last_checkpoint'] == 'last.pt',
            f'{label}: unexpected checkpoint names.')
    best_path, last_path, npz_path = run / summary['best_checkpoint'], run / 'last.pt', run / f'validation_epoch_{epoch:04d}.npz'
    for path in (best_path, last_path, npz_path):
        require(path.is_file(), f'{label}: {path.name} missing.')
    info = {'label': label, 'run': run, 'variant': 'A3', 'method': method, 'epoch': epoch, 'config': config,
            'history': history, 'summary': summary, 'best_path': best_path, 'npz_path': npz_path, 'record': record,
            'trained_train_v2_sha256': trained_v2}
    last = torch.load(last_path, map_location='cpu', weights_only=True)
    e2.verify_payload(info, last, summary['epochs_completed'], 'last.pt')
    info['best_sha256'] = d.sha256(best_path)
    require(last['selection_state']['best_checkpoint_sha256'] == info['best_sha256'],
            f'{label}: best checkpoint differs from the hash recorded in last.pt.')
    del last
    model, state = e2.load_model(info, torch.device('cpu'))   # strict load before any image is read
    info['parameters'] = sum(p.numel() for p in model.parameters())
    del model, state
    info['file_sha256'] = {p.name: d.sha256(p) for p in (*files.values(), best_path, last_path, npz_path)}
    return info


# ---------------------------------------------------------------- step 1: the accepted v2 evaluation
def load_reference(root, project, idrid, codes, versions, device):
    folder = root / REFERENCE
    summary_path = folder / 'evaluation_summary_v2.json'
    require(summary_path.is_file(), f'The accepted v2 evaluation is missing: {folder}')
    require(d.sha256(summary_path) == REFERENCE_SUMMARY_SHA, 'evaluation_summary_v2.json differs from the accepted v2 evaluation.')
    summary = ie.read_json(summary_path)
    require(summary['status'] == 'EVALUATION_COMPLETE', 'The v2 evaluation is not complete.')
    files = {'evaluation_summary_v2.json': REFERENCE_SUMMARY_SHA}
    for name in ('evaluation_config_v2.json', 'predictions_v2.csv', 'validation_reproduction_v2.csv'):
        path = folder / name
        require(path.is_file() and d.sha256(path) == summary['artifacts_sha256'][name], f'{name} differs from the v2 evaluation summary.')
        files[name] = summary['artifacts_sha256'][name]
    config = ie.read_json(folder / 'evaluation_config_v2.json')
    now = {**codes, 'train_v2.py': d.sha256(Path(tv.__file__)), 'evaluate_v2.py': d.sha256(Path(e2.__file__)),
           'evaluate_v1.py': d.sha256(Path(ev.__file__)), 'idrid_evaluate_v1.py': d.sha256(Path(ie.__file__))}
    require(config['code_sha256'] == now, 'The evaluation code differs from the code of the accepted v2 evaluation.')
    require(config['versions'] == versions and config['pillow'] == PIL.__version__,
            'Library versions differ from the accepted v2 evaluation; use the same environment.')
    gpu = torch.cuda.get_device_name(device) if device.type == 'cuda' else None
    require(config['device'] == str(device) and config['gpu'] == gpu,
            f'Hardware differs from the accepted v2 evaluation ({config["device"]}, {config["gpu"]} vs {device}, {gpu}).')
    require(config['aptos_data_sha256'] == project['source_sha256'], 'APTOS split/preprocessing records changed since the v2 evaluation.')
    require(config['idrid']['images_fingerprint'] == idrid['images_fingerprint'] and config['idrid']['images'] == len(idrid['rows']),
            'IDRiD images differ from the accepted v2 evaluation.')
    require(config['seed'] == e2.SEED and config['bootstrap_resamples'] == e2.RESAMPLES and config['logit_tolerance'] == e2.LOGIT_TOLERANCE,
            'Bootstrap or tolerance settings differ from the accepted v2 evaluation.')
    passed = {r['model'] for r in summary['validation_reproduction'] if r['result'] == 'PASS'}
    runs, data = {}, {label: {} for label in REFERENCE_LABELS}
    for label in REFERENCE_LABELS:
        require(label in passed, f'{label}: no validation reproduction PASS in the accepted v2 evaluation.')
        m = config['models'][label]
        require(m['variant'] == 'A3' and m['boundary_weight'] == 50, f'{label}: unexpected model in the accepted v2 evaluation.')
        run = (root / e2.TRAINING / m['run']).resolve()
        for name, digest in m['file_sha256'].items():
            require(d.sha256(run / name) == digest, f'{label}: {name} differs from the accepted v2 evaluation.')
        runs[label] = {'run': run, 'model': m, 'config': ie.read_json(run / 'training_config_v2.json')}
        with np.load(run / f'validation_epoch_{m["selected_epoch"]:04d}.npz', allow_pickle=False) as saved:
            data[label]['aptos_validation'] = {'ids': saved['id_codes'].tolist(), 'labels': saved['labels'].astype(np.int64),
                                               'logits': saved['logits'].astype(np.float64)}
    exp1, exp2a = runs['Exp1_A3']['config'], runs['Exp2a_A3']['config']
    require(exp1['settings'] == exp2a['settings'], 'Exp 1 A3 and Exp 2a A3 settings differ.')
    synthetic = exp2a['core']['synthetic_training_images']
    rows = {}
    for row in d.read_csv(folder / 'predictions_v2.csv'):
        if row['model'] in REFERENCE_LABELS and row['dataset'] in ('aptos_test', 'idrid'):
            rows.setdefault((row['model'], row['dataset']), []).append(row)
    expected = {'aptos_test': [(r['id_code'], int(r['diagnosis'])) for r in project['rows']['test']],
                'idrid': [(r['sample_key'], int(r['dr_grade'])) for r in idrid['rows']]}
    for label in REFERENCE_LABELS:
        for dataset, keys in expected.items():
            saved = rows.get((label, dataset), [])
            require([(r['image_id'], int(r['label'])) for r in saved] == keys,
                    f'{label} {dataset}: saved predictions do not cover the same images in the same order.')
            logits = np.asarray([[float(r[f'logit_{c}']) for c in range(5)] for r in saved], dtype=np.float64)
            require(np.isfinite(logits).all() and np.array_equal(logits.argmax(1), [int(r['predicted']) for r in saved]),
                    f'{label} {dataset}: saved logits and predictions disagree.')
            data[label][dataset] = {'ids': [k for k, _ in keys], 'labels': np.asarray([y for _, y in keys], dtype=np.int64),
                                    'logits': logits}
    return {'folder': folder, 'files': files, 'summary': summary, 'config': config, 'runs': runs, 'data': data,
            'settings': exp1['settings'], 'exp2a_counts': synthetic['train_class_counts'],
            'exp2a_weights': synthetic['train_class_weights']}


# ---------------------------------------------------------------- step 5: measures
def cohorts_of(data, primary):
    """(ids, labels, logits) per cohort; IDRiD primary = the primary subset of the union, in union order."""
    out = {'aptos_validation': data['aptos_validation'], 'aptos_test': data['aptos_test'],
           'idrid_sensitivity': data['idrid']}
    keep = np.asarray([k in primary for k in data['idrid']['ids']])
    out['idrid_primary'] = {'ids': [k for k, kept in zip(data['idrid']['ids'], keep) if kept],
                            'labels': data['idrid']['labels'][keep], 'logits': data['idrid']['logits'][keep]}
    return out


def measures(all_data, idrid, weights):
    results, arrays = {}, {}
    for label in LABELS:
        results[label] = {}
        for cohort, source in cohorts_of(all_data[label], idrid['primary_keys']).items():
            m, probabilities, predicted = e2.score(source['labels'], source['logits'], weights)
            e2.check_quick_measures(source['labels'], predicted, probabilities, m)
            results[label][cohort] = m
            arrays[(label, cohort)] = (source['ids'], source['labels'], predicted, probabilities[:, 2:].sum(1))
    return results, arrays


def same_as_reference(results, arrays, reference):
    """The accepted evaluation's measures and Exp2a_A3 - Exp1_A3 bootstrap, recomputed here from its saved logits."""
    keys = ('qwk', 'accuracy', 'macro_f1', 'mean_recall_134', 'referable_auc', 'macro_auc', 'weighted_loss')
    old = reference['summary']
    for label in REFERENCE_LABELS:
        for cohort in e2.COHORTS:
            a, b = results[label][cohort], old['results'][label][cohort]
            for key in keys:
                same = (a[key] is None and b[key] is None) or (a[key] is not None and b[key] is not None and
                                                               np.allclose(a[key], b[key], rtol=0, atol=1e-12))
                require(same, f'{label} {cohort}: {key} differs from the accepted evaluation.')
            for key in ('confusion_matrix', 'per_class_recall', 'support'):
                require(np.allclose(a[key], b[key], rtol=0, atol=1e-12), f'{label} {cohort}: {key} differs from the accepted evaluation.')
    rows = 0
    for cohort in e2.COHORTS:
        ids, y, pa, ra = arrays[('Exp2a_A3', cohort)]; _, _, pb, rb = arrays[('Exp1_A3', cohort)]
        new = {r['measure']: r for r in e2.paired_bootstrap(y, (pa, ra), (pb, rb))}
        for r in old['bootstrap']:
            if r['cohort'] == cohort and r['contrast'] == 'Exp2a_A3 minus Exp1_A3':
                for key in ('difference', 'ci95_low', 'ci95_high'):
                    require(np.allclose(new[r['measure']][key], r[key], rtol=0, atol=1e-12, equal_nan=True),
                            f'{cohort}: Exp2a_A3 - Exp1_A3 {r["measure"]} {key} differs from the accepted evaluation.')
                rows += 1
    require(rows == len(e2.COHORTS) * len(e2.BOOTSTRAP_MEASURES), 'Accepted bootstrap rows missing.')
    return rows


def bootstraps(arrays):
    out = []
    for a, b in CONTRASTS:
        for cohort in COHORTS:
            ids_a, y_a, pred_a, ref_a = arrays[(a, cohort)]; ids_b, y_b, pred_b, ref_b = arrays[(b, cohort)]
            require(ids_a == ids_b and np.array_equal(y_a, y_b), f'{cohort}: {a} and {b} were scored on different images.')
            for row in e2.paired_bootstrap(y_a, (pred_a, ref_a), (pred_b, ref_b)):
                out.append({'contrast': f'{a} minus {b}', 'cohort': cohort, **row, 'resamples': e2.RESAMPLES,
                            'seed': e2.SEED, 'unit': 'image'})
    return out


def rule_check(rows):
    out = []
    for a, b in CONTRASTS:
        pick = {r['measure']: r for r in rows if r['contrast'] == f'{a} minus {b}' and r['cohort'] == 'aptos_validation'}
        recall, qwk = pick['mean_recall_134'], pick['qwk']
        one = (recall['ci95_low'] > 0) if math.isfinite(recall['ci95_low']) else None
        two = (qwk['ci95_low'] >= QWK_MARGIN) if math.isfinite(qwk['ci95_low']) else None
        out.append({'contrast': f'{a} minus {b}', 'cohort': 'aptos_validation',
                    'mean_recall_134_difference': recall['difference'], 'mean_recall_134_ci95_low': recall['ci95_low'],
                    'mean_recall_134_ci95_high': recall['ci95_high'], 'qwk_difference': qwk['difference'],
                    'qwk_ci95_low': qwk['ci95_low'], 'qwk_ci95_high': qwk['ci95_high'],
                    'condition_1_minority_recall_ci_above_0': one, 'condition_2_qwk_ci_low_at_least_minus_0_02': two,
                    'both_conditions_met': None if None in (one, two) else (one and two)})
    return out


def finite(value):
    """JSON form: undefined values (a measure with no images of a grade, an empty interval) become null."""
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def tables(results, arrays, all_data, idrid, weights, infos):
    table, per_class, confusion, partitions = [], [], [], []
    split_of = {r['sample_key']: r['official_split'] for r in idrid['rows']}
    for label in LABELS:
        for cohort in COHORTS:
            m = results[label][cohort]
            table.append({'model': label, 'run': infos[label]['run'], 'epoch': infos[label]['epoch'], 'cohort': cohort,
                          'samples': m['samples'], **{k: m[k] for k in (*ev.METRICS, 'mean_recall_134', 'weighted_loss',
                          'macro_auc', 'referable_auc', 'referable_sensitivity', 'referable_specificity')},
                          **{f'predicted_{g}': m['predicted_counts'][g] for g in range(5)}})
            for g in range(5):
                per_class.append({'model': label, 'cohort': cohort, 'grade': g, 'support': m['support'][g],
                                  'predicted': m['predicted_counts'][g], 'precision': m['per_class_precision'][g],
                                  'recall': m['per_class_recall'][g], 'f1': m['per_class_f1'][g], 'auc': m['per_class_auc'][g]})
                confusion.append({'model': label, 'cohort': cohort, 'true_grade': g,
                                  **{f'predicted_{j}': m['confusion_matrix'][g][j] for j in range(5)}})
            if cohort.startswith('idrid'):
                source = cohorts_of(all_data[label], idrid['primary_keys'])[cohort]
                for part in ('training', 'testing'):
                    inside = np.asarray([split_of[k] == part for k in source['ids']])
                    sm, _, _ = e2.score(source['labels'][inside], source['logits'][inside], weights)
                    partitions.append({'model': label, 'cohort': cohort, 'official_partition': part, 'samples': sm['samples'],
                                       **{k: sm[k] for k in ev.METRICS}})
    predictions = []
    for dataset in ('aptos_validation', 'aptos_test', 'idrid'):
        source = all_data[LABEL][dataset]
        _, probabilities, predicted = e2.score(source['labels'], source['logits'], weights)
        for k, (key, y) in enumerate(zip(source['ids'], source['labels'])):
            predictions.append({'model': LABEL, 'dataset': dataset, 'image_id': key, 'label': int(y),
                                'official_split': split_of.get(key) if dataset == 'idrid' else None,
                                'in_primary': (key in idrid['primary_keys']) if dataset == 'idrid' else None,
                                'predicted': int(predicted[k]),
                                **{f'logit_{c}': float(source['logits'][k, c]) for c in range(5)},
                                **{f'probability_{c}': float(probabilities[k, c]) for c in range(5)}})
    return table, per_class, confusion, partitions, predictions


def word(condition):
    return 'undefined' if condition is None else ('met' if condition else 'not met')


def print_results(results, rows, rules, counts):
    fmt = e2.fmt
    names = {'aptos_validation': 'APTOS validation', 'aptos_test': 'APTOS test', 'idrid_primary': 'IDRiD primary',
             'idrid_sensitivity': 'IDRiD sensitivity'}
    print('\nRESULTS (accuracy | QWK | macro-F1 | mean recall of grades 1, 3, 4)', flush=True)
    for cohort in COHORTS:
        print(f'  {names[cohort]} ({sum(counts[cohort])} images, per grade {counts[cohort]})')
        for label in LABELS:
            m = results[label][cohort]
            print(f'    {label:9s} {fmt(m["accuracy"])} | {fmt(m["qwk"], 4)} | {fmt(m["macro_f1"])} | {fmt(m["mean_recall_134"])} | '
                  f'recall per grade {" / ".join(fmt(r) for r in m["per_class_recall"])} | predicted {m["predicted_counts"]}')
    print(f'\nPAIRED BOOTSTRAP ({e2.RESAMPLES:,} resamples, 95% interval)')
    for a, b in CONTRASTS:
        print(f'  {a} minus {b}')
        for row in rows:
            if row['contrast'] == f'{a} minus {b}' and row['measure'] in ('qwk', 'accuracy', 'macro_f1', 'recall_1', 'recall_2',
                                                                          'mean_recall_134', 'referable_auc'):
                print(f'    {names[row["cohort"]]:17s} {row["measure"]:16s} {row["difference"]:+.4f} '
                      f'[{row["ci95_low"]:+.4f}, {row["ci95_high"]:+.4f}]')
    print('\nRULE OF 4 DEC 2026 (validation): condition 1 = mean recall 1/3/4 CI above 0; condition 2 = QWK CI low >= -0.02')
    for r in rules:
        print(f'  {r["contrast"]:24s} mean recall 1/3/4 {r["mean_recall_134_difference"]:+.4f} '
              f'[{r["mean_recall_134_ci95_low"]:+.4f}, {r["mean_recall_134_ci95_high"]:+.4f}] -> condition 1 '
              f'{word(r["condition_1_minority_recall_ci_above_0"])} | QWK {r["qwk_difference"]:+.4f} '
              f'[{r["qwk_ci95_low"]:+.4f}, {r["qwk_ci95_high"]:+.4f}] -> condition 2 '
              f'{word(r["condition_2_qwk_ci_low_at_least_minus_0_02"])}')


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=PROJECT_ROOT, help='project root (default: folder above v2/)')
    parser.add_argument('--run', help='Exp 3 run folder name (default: the only finished Exp 3 run)')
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
        t1.seed_runtime(e2.SEED)   # deterministic kernels and no TF32, as in training and in evaluate_v2.py
        root = args.root.resolve()
        with e2.Progress() as progress:
            # Step 1
            project = d.load_project(root)
            weights, _ = classifier.training_class_weights(project['rows']['train'])   # real images only
            codes = {Path(m.__file__).name: d.sha256(Path(m.__file__)) for m in (*t1.MODULES, t1)}
            versions = ev.runtime_versions()
            idrid = e2.load_idrid(root, progress)
            progress.reset('checking the accepted v2 evaluation and the Exp 1 A3 / Exp 2a A3 run files')
            reference = load_reference(root, project, idrid, codes, versions, device)
            print(f'Reference | {REFERENCE.rsplit("/", 1)[-1]} | summary, predictions, code, versions, hardware, IDRiD images and '
                  f'the Exp1_A3 / Exp2a_A3 run files: PASS', flush=True)
            run = find_run(root, args.run)
            progress.reset(f'checking {LABEL} records and checkpoint')
            info = check_exp3(run, project, weights, codes, versions, reference)
            r = info['record']
            print(f'{LABEL} | A3 | {run.name} | epoch {info["epoch"]} of {info["summary"]["epochs_completed"]} | '
                  f'{r["copies"]} copied rows (per grade {r["counts_by_grade"]}) | training counts {r["train_class_counts"]} '
                  f'= Exp 2a: {r["train_class_counts"] == reference["exp2a_counts"]} | records, selection rule, strict load: PASS', flush=True)
            images = sum(1 for p in idrid['sources'] if p.suffix == '.png')
            print(f'IDRiD | {images} images ({len(idrid["primary_keys"])} in the primary cohort) match their SHA-256: PASS '
                  f'(no image decoded)', flush=True)
            if args.check_only:
                print('\nCHECK ONLY: PASS | no image decoded, no model output computed, nothing written')
                return 0
            output = root / OUTPUT / ('exp3_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:6])
            output.mkdir(parents=True, exist_ok=False)
            batch_size = info['config']['settings']['batch_size']
            require(batch_size == reference['config']['batch_size'], 'Batch size differs from the accepted v2 evaluation.')
            identity = {
                'version': 'evaluation_exp3_v2', 'command': sys.argv, 'device': str(device),
                'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                'map_workers': workers, 'cpus': len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count(),
                'batch_size': batch_size, 'seed': e2.SEED, 'logit_tolerance': e2.LOGIT_TOLERANCE,
                'bootstrap_resamples': e2.RESAMPLES, 'contrasts': [f'{a} minus {b}' for a, b in CONTRASTS], 'rule': RULE,
                'versions': versions, 'python_executable': sys.executable, 'pillow': PIL.__version__, 'platform': platform.platform(),
                'code_sha256': {**reference['config']['code_sha256'], 'oversample_v2.py': d.sha256(Path(ov.__file__)),
                                'evaluate_exp3_v2.py': d.sha256(Path(__file__))},
                'aptos_data_sha256': project['source_sha256'],
                'reference_evaluation': {'folder': REFERENCE, 'files_sha256': reference['files'],
                                         'models': {k: reference['config']['models'][k] for k in REFERENCE_LABELS}},
                'exp3_model': {'run': run.name, 'variant': 'A3', 'superpixel_method': info['method'],
                               'boundary_weight': tv.BOUNDARY_WEIGHT[info['method']], 'selected_epoch': info['epoch'],
                               'epochs_completed': info['summary']['epochs_completed'], 'best_checkpoint_sha256': info['best_sha256'],
                               'train_v2_sha256_at_training': info['trained_train_v2_sha256'],
                               'core_fingerprint': info['config']['core_fingerprint'], 'oversampled_training_images': r,
                               'parameters': info['parameters'], 'file_sha256': info['file_sha256']},
                'idrid': {'images': len(idrid['rows']), 'primary': len(idrid['primary_keys']),
                          'images_fingerprint': idrid['images_fingerprint']},
                'validation_source': 'training npz of the selected epoch for all three models',
                'sources': {**e2.SOURCES, 'rule': 'v2 decisions evidence pack of 4 Dec 2026 (project notes), section 5'}}
            ev.write_json(output / 'evaluation_config_exp3.json', identity)

            # Step 5, part 1: the accepted evaluation recomputed here before anything new is computed.
            weights_np = weights.numpy().astype(np.float64)
            progress.reset('recomputing the accepted Exp1_A3 / Exp2a_A3 measures and bootstrap')
            all_data = dict(reference['data'])
            partial, partial_arrays = {}, {}
            for label in REFERENCE_LABELS:
                partial[label] = {}
                for cohort, source in cohorts_of(all_data[label], idrid['primary_keys']).items():
                    m, probabilities, predicted = e2.score(source['labels'], source['logits'], weights_np)
                    partial[label][cohort] = m
                    partial_arrays[(label, cohort)] = (source['ids'], source['labels'], predicted, probabilities[:, 2:].sum(1))
            checked = same_as_reference(partial, partial_arrays, reference)
            print(f'Reference recomputed | measures of 2 models x 3 cohorts and {checked} bootstrap rows equal the accepted '
                  f'evaluation: PASS', flush=True)

            # Step 2
            model, state = e2.load_model(info, device)
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            record, out = e2.reproduce_validation(info, model, state, project, weights.to(device), device, workers, progress)
            e2.write_csv(output / 'validation_reproduction_exp3.csv', [record])
            with np.load(info['npz_path'], allow_pickle=False) as saved:
                all_data[LABEL] = {'aptos_validation': {'ids': saved['id_codes'].tolist(), 'labels': saved['labels'].astype(np.int64),
                                                        'logits': saved['logits'].astype(np.float64)}}
            for label in REFERENCE_LABELS:
                require(all_data[label]['aptos_validation']['ids'] == all_data[LABEL]['aptos_validation']['ids'] and
                        np.array_equal(all_data[label]['aptos_validation']['labels'], all_data[LABEL]['aptos_validation']['labels']),
                        f'{label}: validation images or labels differ from {LABEL}.')

            # Step 3
            test = d.AptosDataset(project, 'test', seed=e2.SEED, verify_file_hash=True)
            require(test.augment is None and test.rows == project['rows']['test'], 'Test dataset changed or augmented.')
            all_data[LABEL]['aptos_test'] = e2.predict(model, state, test, lambda r: int(r['diagnosis']), batch_size, device,
                                                       workers, progress, f'APTOS TEST {LABEL}')
            print(f'APTOS TEST | {LABEL} | {len(test)} images predicted', flush=True)

            # Step 4
            external = ie.ExternalDataset({'root': idrid['root'], 'rows': [dict(r, id_code=r['sample_key']) for r in idrid['rows']]})
            all_data[LABEL]['idrid'] = e2.predict(model, state, external, lambda r: int(r['dr_grade']), batch_size, device,
                                                  workers, progress, f'IDRiD {LABEL}')
            print(f'IDRiD | {LABEL} | {len(external)} images predicted', flush=True)
            peak = ({'allocated_mib': torch.cuda.max_memory_allocated(device) / 2**20,
                     'reserved_mib': torch.cuda.max_memory_reserved(device) / 2**20} if device.type == 'cuda' else None)
            for dataset in ('aptos_test', 'idrid'):
                for label in REFERENCE_LABELS:
                    require(all_data[label][dataset]['ids'] == all_data[LABEL][dataset]['ids'] and
                            np.array_equal(all_data[label][dataset]['labels'], all_data[LABEL][dataset]['labels']),
                            f'{dataset}: {label} and {LABEL} cover different images.')

            # Step 5, part 2
            progress.reset('measures, paired bootstrap and tables')
            results, arrays = measures(all_data, idrid, weights_np)
            rows = bootstraps(arrays)
            rules = rule_check(rows)
            infos = {label: {'run': reference['config']['models'][label]['run'],
                             'epoch': reference['config']['models'][label]['selected_epoch']} for label in REFERENCE_LABELS}
            infos[LABEL] = {'run': run.name, 'epoch': info['epoch']}
            table, per_class, confusion, partitions, predictions = tables(results, arrays, all_data, idrid, weights_np, infos)
            primary_rows = [x for x in idrid['rows'] if x['sample_key'] in idrid['primary_keys']]
            counts = {'aptos_validation': e2.class_counts(project['rows']['validation'], 'diagnosis'),
                      'aptos_test': e2.class_counts(project['rows']['test'], 'diagnosis'),
                      'idrid_primary': e2.class_counts(primary_rows, 'dr_grade'),
                      'idrid_sensitivity': e2.class_counts(idrid['rows'], 'dr_grade')}
            for label in LABELS:
                for cohort in COHORTS:
                    require(results[label][cohort]['support'] == counts[cohort], f'{label} {cohort}: incomplete scoring cohort.')
            # Inputs unchanged during the run.
            for path, expected_sha in idrid['sources'].items():
                require(d.sha256(path) == expected_sha, f'Input changed during the evaluation: {path}')
            for name, expected_sha in info['file_sha256'].items():
                require(d.sha256(run / name) == expected_sha, f'Training file changed during the evaluation: {run / name}')
            for name, expected_sha in reference['files'].items():
                require(d.sha256(reference['folder'] / name) == expected_sha, f'Reference file changed during the evaluation: {name}')
            for label in REFERENCE_LABELS:
                m = reference['config']['models'][label]
                for name, expected_sha in m['file_sha256'].items():
                    require(d.sha256(reference['runs'][label]['run'] / name) == expected_sha, f'{label}: {name} changed during the evaluation.')
            e2.write_csv(output / 'metrics_exp3.csv', table)
            e2.write_csv(output / 'per_class_exp3.csv', per_class)
            e2.write_csv(output / 'confusion_exp3.csv', confusion)
            e2.write_csv(output / 'idrid_official_partition_metrics_exp3.csv', partitions)
            e2.write_csv(output / 'bootstrap_exp3.csv', rows)
            e2.write_csv(output / 'rule_check_exp3.csv', rules)
            e2.write_csv(output / 'predictions_exp3.csv', predictions)
            artifacts = {p.name: d.sha256(p) for p in sorted(output.glob('*')) if p.is_file()}
            summary = {'status': 'EVALUATION_COMPLETE', 'version': 'evaluation_exp3_v2',
                       'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                       'models': list(LABELS), 'cohort_counts': counts, 'validation_reproduction': record,
                       'reference_recomputed': {'measures': 'equal', 'bootstrap_rows': checked},
                       'results': results, 'bootstrap': rows, 'rule': RULE, 'rule_check': rules,
                       'images_predicted': {'aptos_validation': len(project['rows']['validation']),
                                            'aptos_test': len(project['rows']['test']), 'idrid': len(idrid['rows'])},
                       'cuda_peak_memory': peak, 'elapsed_seconds': time.perf_counter() - STARTED, 'artifacts_sha256': artifacts,
                       'notes': ['Exp1_A3 and Exp2a_A3 were not run again: test/IDRiD logits from the accepted v2 evaluation, '
                                 'validation logits from their training npz; all hash-checked.',
                                 'Validation measures of all three models use the training npz of the selected epoch; the '
                                 'live validation pass of Exp3_A3 is the reproduction check only.',
                                 'Checkpoints were chosen on validation QWK during training; nothing here selects or tunes.',
                                 'Weighted loss uses the real-image APTOS training class weights (diagnostic only).',
                                 'Bootstrap intervals are paired over images; APTOS test has one duplicate pair (523 groups).']}
            ev.write_json(output / 'evaluation_summary_exp3.json', finite(summary))
            print_results(results, rows, rules, counts)
            target = e2.archive(output)
        print(f'\nEVALUATION COMPLETE | Exp 3 | validation reproduction PASS | elapsed {e2.clock(time.perf_counter() - STARTED)}')
        print(f'Saved: {output}\nDownload: {target} ({target.stat().st_size / 2**20:.1f} MB)')
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        message = f'{type(exc).__name__}: {exc}'
        print(f'\nEVALUATION STOPPED | {message}', flush=True)
        if output is not None and output.is_dir():
            ev.write_json(output / 'evaluation_status_exp3.json', {'status': 'STOPPED', 'error': message})
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
