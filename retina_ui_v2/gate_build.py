"""Build and report the Retina Insight upload check (fundus_gate.py). Run on the deployment GPU.

From the CP2 root, in the CP2 virtual environment:

  python retina_ui_v2/gate_build.py
      1. A3 CLS features of the 2,453 training images (the bank) and the 527
         validation images; threshold = keeps 95% of the validation images.
      2. With the threshold fixed: scores of the 524 APTOS test images and the
         502 IDRiD primary images, and of the two app samples.
      About one hour. Finished parts are saved and reused if the run stops.

  python retina_ui_v2/gate_build.py --nonfundus environment/nonfundus_test
      Scores every file in a folder of non-fundus images with the fixed threshold,
      through the same upload checks as the app. Run only after the build.

Test and IDRiD logits are compared with the saved A3 evaluation tables, so the
feature path is the evaluated model. No image is written; reports contain no pixels.
"""
from __future__ import annotations
import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import uuid

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parent

from _baseline import prototype_core_v1 as core
import fundus_gate as fg

APTOS_REFERENCE = ('environment/data_audit/evaluation_v1/test_A0_A3_v1/A3_predictions_v1.csv',
                   'b1ff8c51ac63c5a411d5038934c6948af5949f604dae043bc4748318aa6554df')
IDRID_REFERENCE = ('environment/data_audit/idrid_evaluation_v1/external_A0_A3_v1/A3_external_predictions_v1.csv',
                   '1e7985eb2eee90ac58fb94a683de9cda7d86cafbc8a6663911c01299a9dff48b')
IDRID_COHORT = ('environment/data_audit/idrid_preprocessing_v1/aligned_384_v1/idrid_classification_primary_384_v1.csv',
                'f9621cbd4fa713641651cca1cb095bef680abf41e3f3f385bef8434d123d57af')
IDRID_IMAGES = 'IDRiD/processed_384_v1'
APTOS_IMAGES = 'processed_images_384_v1'
EXPECTED = {'train': 2453, 'validation': 527, 'test': 524, 'idrid_primary': 502}
LOGIT_TOLERANCE = 5e-4
PART_VERSION = 'gate_part_v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Item:
    key: str
    path: Path
    sha256: str
    label: int


def read_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def pinned(root, entry):
    path = root / entry[0]
    require(path.is_file() and fg.file_sha(path) == entry[1], f'Pinned file missing or changed: {entry[0]}')
    return path


def collect_sets(root, engine):
    """APTOS splits from the verified project records; IDRiD primary cohort from the pinned cohort file."""
    project = engine.project
    sets = {}
    for split in ('train', 'validation', 'test'):
        rows = sorted(project['rows'][split], key=lambda r: r['id_code'])
        sets[split] = [Item(r['id_code'], root / APTOS_IMAGES / (r['id_code'] + '.png'),
                            project['processed'][r['id_code']]['output_sha256'], int(r['diagnosis'])) for r in rows]
    cohort = [r for r in read_csv(pinned(root, IDRID_COHORT)) if r['primary_classification'] == 'True']
    sets['idrid_primary'] = [Item(r['sample_key'], root / IDRID_IMAGES / r['processed_rgb_path'],
                                  r['processed_rgb_sha256'], int(r['dr_grade']))
                             for r in sorted(cohort, key=lambda r: r['sample_key'])]
    return sets


def load_references(root):
    """Saved A3 logits of the accepted test and IDRiD evaluations (cross-check only)."""
    aptos = {r['id_code']: (int(r['true_label']), [float(r[f'logit_{c}']) for c in range(5)])
             for r in read_csv(pinned(root, APTOS_REFERENCE))}
    idrid = {r['sample_key']: (int(r['label']), [float(r[f'logit_{c}']) for c in range(5)])
             for r in read_csv(pinned(root, IDRID_REFERENCE)) if r['in_primary'] == 'True'}
    return {'test': aptos, 'idrid_primary': idrid}


def check_sets(sets, expected=EXPECTED):
    require(set(sets) == set(expected), 'Unexpected image sets.')
    for name, items in sets.items():
        keys = [i.key for i in items]
        require(len(items) == expected[name] == len(set(keys)), f'{name}: expected {expected[name]} distinct images.')
    aptos = [set(i.key for i in sets[s]) for s in ('train', 'validation', 'test')]
    require(not (aptos[0] & aptos[1] or aptos[0] & aptos[2] or aptos[1] & aptos[2]), 'APTOS splits overlap.')


def read_model_input(item):
    require(item.path.is_file() and fg.file_sha(item.path) == item.sha256, f'Image missing or changed: {item.key}')
    with Image.open(item.path) as im:
        require(im.format == 'PNG' and im.mode == 'RGB' and im.size == (384, 384), f'Not a 384 x 384 RGB PNG: {item.key}')
        return np.asarray(im).copy()


class Clock:
    def __init__(self, log, total):
        self.log, self.total, self.done, self.start = log, total, 0, time.perf_counter()

    def step(self, label):
        self.done += 1
        if self.done == 1 or self.done % 50 == 0 or self.done == self.total:
            spent = time.perf_counter() - self.start
            left = spent / self.done * (self.total - self.done)
            self.log(f'  {label}: {self.done}/{self.total} | {spent/60:.1f} min spent, about {left/60:.0f} min left')


def part_meta(name, items, engine_checkpoint):
    return {'version': PART_VERSION, 'set': name, 'checkpoint_sha256': engine_checkpoint,
            'fundus_gate_sha256': fg.text_sha(fg.__file__),
            'keys_sha256': hashlib.sha256('\n'.join(f'{i.key} {i.sha256}' for i in items).encode()).hexdigest()}


def features_for(engine, name, items, parts, checkpoint, clock):
    """Features and logits of one set; a saved part is reused only if it matches exactly."""
    meta = part_meta(name, items, checkpoint)
    path = parts / f'{name}.npz'
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            saved = json.loads(str(data['meta']))
            if saved == meta and list(data['keys']) == [i.key for i in items]:
                clock.done += len(items)
                return np.asarray(data['features']), np.asarray(data['logits']), True
    features, logits = [], []
    for item in items:
        rgb = read_model_input(item)
        with engine.lock:
            f, z = fg.cls_feature(engine, rgb)
        features.append(f); logits.append(z)
        clock.step(name)
    fg.frozen_state_check(engine)
    features, logits = np.stack(features), np.stack(logits)
    tmp = parts / f'{name}.{uuid.uuid4().hex[:8]}.tmp.npz'
    np.savez(tmp, meta=np.array(json.dumps(meta)), keys=np.array([i.key for i in items]),
             features=features, logits=logits)
    tmp.replace(path)
    return features, logits, False


def cross_check(name, items, logits, reference):
    require(set(reference) == {i.key for i in items}, f'{name}: images differ from the saved evaluation.')
    worst, changed = 0.0, 0
    for item, z in zip(items, logits):
        label, saved = reference[item.key]
        require(label == item.label, f'{name}: label differs for {item.key}.')
        worst = max(worst, float(np.abs(np.asarray(saved) - z).max()))
        changed += int(np.argmax(saved) != np.argmax(z))
    require(worst <= LOGIT_TOLERANCE and changed == 0,
            f'{name}: logits differ from the saved evaluation (max {worst:.2e}, {changed} changed predictions).')
    return {'images': len(items), 'max_abs_logit_difference': worst, 'changed_predictions': changed}


def quantiles(scores):
    q = np.percentile(np.asarray(scores, dtype=np.float64), [0, 5, 50, 95, 100])
    return dict(zip(('min', 'p05', 'median', 'p95', 'max'), map(float, q)))


def describe(items, scores, logits, threshold):
    kept = np.asarray(scores) <= threshold
    labels = np.asarray([i.label for i in items]); predicted = np.asarray(logits).argmax(1)
    correct = predicted == labels
    by_grade = {str(g): {'images': int((labels == g).sum()), 'kept': int(((labels == g) & kept).sum())} for g in range(5)}
    return {'images': len(items), 'kept': int(kept.sum()), 'withheld': int((~kept).sum()),
            'kept_share': float(kept.mean()), 'scores': quantiles(scores), 'by_true_grade': by_grade,
            'A3_correct_among_kept': [int(correct[kept].sum()), int(kept.sum())],
            'A3_correct_among_withheld': [int(correct[~kept].sum()), int((~kept).sum())],
            'withheld_predicted_grade_counts': np.bincount(predicted[~kept], minlength=5).tolist()}


def score_samples(root, engine, gate):
    import app
    out = {}
    for key, path in app.sample_paths(root).items():
        if path is None:
            out[key] = {'available': False}
            continue
        prepared = core.prepare(path, engine.preprocess)
        verdict = gate.check(engine, prepared.rgb)
        out[key] = {'available': True, 'file_sha256': fg.file_sha(path), **verdict}
    return out


def write_csv(path, rows):
    with open(path, 'x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def build(root, engine, sets, references, checkpoint, log=print, samples=True, expected=EXPECTED):
    started = time.perf_counter()
    folder = root / fg.FOLDER
    summary_path = folder / fg.SUMMARY_NAME
    if summary_path.is_file() and json.loads(summary_path.read_text(encoding='utf-8')).get('status') == fg.BUILD_STATUS:
        raise ValueError(f'A completed upload check already exists in {fg.FOLDER}. It is not replaced.')
    parts = folder / 'parts'; parts.mkdir(parents=True, exist_ok=True)
    check_sets(sets, expected)
    clock = Clock(log, sum(len(v) for v in sets.values()))
    log(f'Computing A3 CLS features for {clock.total} images (training, validation, test, IDRiD primary).')
    features, logits, reused = {}, {}, {}
    for name in ('train', 'validation', 'test', 'idrid_primary'):
        features[name], logits[name], reused[name] = features_for(engine, name, sets[name], parts, checkpoint, clock)
        log(f'  {name}: done' + (' (saved part reused)' if reused[name] else ''))
    agreement = {name: cross_check(name, sets[name], logits[name], references[name]) for name in ('test', 'idrid_primary')}
    log('Test and IDRiD logits agree with the saved A3 evaluation.')

    # Bank and threshold: training and validation images only.
    bank_path = folder / fg.BANK_NAME
    bank = features['train'].astype(np.float32)
    validation_scores = np.asarray([fg.kth_distance(f, bank) for f in features['validation']])
    threshold = fg.threshold_from(validation_scores)
    tmp = folder / f'bank.{uuid.uuid4().hex[:8]}.tmp.npz'
    np.savez(tmp, train_ids=np.array([i.key for i in sets['train']]), train_features=bank,
             validation_ids=np.array([i.key for i in sets['validation']]), validation_scores=validation_scores)
    tmp.replace(bank_path)
    with np.load(bank_path, allow_pickle=False) as data:
        stored = np.asarray(data['train_features'])
    require(np.array_equal(stored, bank), 'Stored bank differs.')
    gate = fg.Gate(stored, threshold, {})
    log(f'Threshold fixed from the validation images: {threshold:.6f} (k = {fg.K}, keeps {fg.RETAIN:.0%}).')

    # Only now, with the threshold fixed: test, IDRiD and the samples.
    scores = {'validation': validation_scores,
              'test': np.asarray([gate.score(f) for f in features['test']]),
              'idrid_primary': np.asarray([gate.score(f) for f in features['idrid_primary']])}
    results = {name: describe(sets[name], scores[name], logits[name], threshold) for name in scores}
    rows = [{'set': name, 'key': item.key, 'true_grade': item.label, 'A3_predicted_grade': int(np.argmax(z)),
             'score': f'{s:.6f}', 'kept': bool(s <= threshold)}
            for name in scores for item, z, s in zip(sets[name], logits[name], scores[name])]
    time_tag = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    scores_path = folder / f'gate_scores_{time_tag}.csv'
    write_csv(scores_path, rows)
    sample_scores = score_samples(root, engine, gate) if samples else {}
    fg.frozen_state_check(engine)
    summary = {
        'status': fg.BUILD_STATUS, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'method': 'k-th nearest-neighbour distance on L2-normalised penultimate (final CLS) features '
                  '(Sun, Ming, Zhu and Li, 2022, ICML, PMLR 162, 20827-20840)',
        'k': fg.K, 'retain': fg.RETAIN, 'threshold': threshold,
        'threshold_rule': 'ceil(0.95 x 527) = 501st smallest of the 527 validation scores; score <= threshold is kept; '
                          'set before any test, IDRiD, sample or non-fundus image was scored',
        'checkpoint_sha256': checkpoint, 'bank_sha256': fg.file_sha(bank_path),
        'scores_file': scores_path.name, 'scores_sha256': fg.file_sha(scores_path),
        'code_sha256': {'fundus_gate.py': fg.text_sha(fg.__file__), 'gate_build.py': fg.text_sha(__file__)},
        'references': {'APTOS test': APTOS_REFERENCE, 'IDRiD': IDRID_REFERENCE, 'IDRiD cohort': IDRID_COHORT},
        'agreement_with_saved_evaluation': agreement, 'results': results, 'samples': sample_scores,
        'parts_reused': reused, 'elapsed_seconds': time.perf_counter() - started,
        'versions': engine.ar.ev.runtime_versions() if hasattr(engine.ar, 'ev') else None,
        'optimizer_steps': 0, 'non_fundus_images_used': 0,
    }
    tmp = folder / f'summary.{uuid.uuid4().hex[:8]}.tmp.json'
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(summary_path)
    try:
        fg.Gate.load(root, checkpoint)  # the app's own loading checks must pass
    except Exception as exc:
        summary.update(status='GATE_BUILD_FAILED', failure=f'{type(exc).__name__}: {exc}')
        summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
        raise
    return summary


def score_folder(root, engine, folder, checkpoint, log=print):
    """Non-fundus images through the app's file checks and the fixed upload check."""
    gate = fg.Gate.load(root, checkpoint)
    folder = Path(folder) if Path(folder).is_absolute() else root / folder
    require(folder.is_dir(), f'Folder not found: {folder}')
    files = sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith('.'))
    require(files, 'The folder has no files.')
    rows = []
    for path in files:
        row = {'file': path.name, 'file_sha256': fg.file_sha(path), 'outcome': '', 'message': '',
               'score': '', 'prediction_if_graded': ''}
        try:
            prepared = core.prepare(path, engine.preprocess)
        except core.InputError as exc:
            row.update(outcome='not accepted by file checks', message=str(exc)); rows.append(row); continue
        except Exception as exc:
            row.update(outcome='could not be prepared', message=type(exc).__name__); rows.append(row); continue
        verdict = gate.check(engine, prepared.rgb)
        row.update(outcome='graded' if verdict['accepted'] else 'not graded (upload check)',
                   score=f"{verdict['score']:.6f}", prediction_if_graded=verdict['prediction_if_graded'])
        rows.append(row)
    fg.frozen_state_check(engine)
    counts = {o: sum(r['outcome'] == o for r in rows) for o in
              ('graded', 'not graded (upload check)', 'not accepted by file checks', 'could not be prepared')}
    reached = counts['graded'] + counts['not graded (upload check)']
    tag = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8]
    out = root / fg.FOLDER
    write_csv(out / f'nonfundus_{tag}.csv', rows)
    report = {'status': 'NONFUNDUS_CHECK_COMPLETE', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'files': len(rows), 'counts': counts, 'reached_upload_check': reached,
              'not_graded_share_of_reached': (counts['not graded (upload check)'] / reached) if reached else None,
              'threshold': gate.threshold, 'build_created_utc': gate.summary['created_utc'],
              'bank_sha256': gate.summary['bank_sha256'], 'table': f'nonfundus_{tag}.csv',
              'table_sha256': fg.file_sha(out / f'nonfundus_{tag}.csv'),
              'prediction_counts_if_graded_without_check': np.bincount(
                  [int(r['prediction_if_graded']) for r in rows if r['prediction_if_graded'] != ''], minlength=5).tolist()}
    (out / f'nonfundus_{tag}.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--nonfundus', type=Path, help='Folder of non-fundus images to score after the build.')
    args = parser.parse_args(); root = args.root.resolve()
    if not (root / 'train_v1.py').is_file():
        parser.exit(2, 'Run from the CP2 project with retina_ui_v2 inside it, or specify --root.\n')
    sys.path.insert(1, str(root))
    try:
        print('Checking the frozen A3 checkpoint and project records…', flush=True)
        engine = core.load_engine(root)
        if args.nonfundus:
            r = score_folder(root, engine, args.nonfundus, core.CHECKPOINT_SHA, log=lambda m: print(m, flush=True))
            c = r['counts']
            print(f"NON-FUNDUS CHECK DONE | {r['files']} files | not graded by the upload check: "
                  f"{c['not graded (upload check)']} of {r['reached_upload_check']} | graded: {c['graded']} | "
                  f"refused by file checks: {c['not accepted by file checks']} | report {r['table']}")
        else:
            s = build(root, engine, collect_sets(root, engine), load_references(root), core.CHECKPOINT_SHA,
                      log=lambda m: print(m, flush=True))
            res = s['results']
            print('GATE BUILD DONE | threshold {:.6f} | kept: validation {}/{}, APTOS test {}/{}, IDRiD {}/{} | {:.0f} min'.format(
                s['threshold'], *(v for n in ('validation', 'test', 'idrid_primary') for v in (res[n]['kept'], res[n]['images'])),
                s['elapsed_seconds'] / 60))
        return 0
    except KeyboardInterrupt:
        print('Stopped. Finished parts are kept and reused next time.'); return 1
    except Exception as exc:
        print(f'GATE BUILD STOPPED | {type(exc).__name__}: {exc}', flush=True); return 1


if __name__ == '__main__':
    raise SystemExit(main())
