r"""Paired bootstrap comparison of two training runs on their saved VALIDATION predictions.

Run from the project root (C:\CP2). Needs numpy only; no model is loaded or rerun.

    python v2/compare_v2.py --a environment/data_audit/training_v2/<cosine run> \
                            --b environment/data_audit/training_v2/<plateau run> --pilot
    python v2/compare_v2.py --a environment/data_audit/training_v1/<v1 run> --b environment/data_audit/training_v2/<v2 run>

Each run folder must contain its training summary (training_summary_v2.json or
training_summary_v1.json) and validation_epoch_XXXX.npz for its best epoch (the
checkpoint that would be used). Both runs are scored on the same 527 validation
images; every bootstrap resample draws image positions with replacement and
scores both runs on that same draw ("paired"). The interval for B - A is the
2.5th to 97.5th percentile of the resampled differences.

--pilot applies the decision rule fixed before the pilot (evidence pack, section 2):
A must be the cosine run and B the ReduceLROnPlateau run, same variant and settings
apart from the schedule. If the 95% interval of QWK(B) - QWK(A) lies above 0, use
ReduceLROnPlateau for all remaining runs; otherwise keep cosine.
The report is printed and saved to environment/data_audit/training_v2/comparisons/.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def metrics_from_confusion(confusion):
    """Same definitions as train_v1.metrics_from_confusion (fixed labels 0-4, quadratic weights /16)."""
    cm = np.asarray(confusion, dtype=np.float64)
    n = float(cm.sum()); true = cm.sum(1); pred = cm.sum(0)
    distance = (np.arange(5)[:, None] - np.arange(5)[None, :]) ** 2 / 16.
    expected = np.outer(true, pred) / n; denom = float((distance * expected).sum())
    qwk = 1 - float((distance * cm).sum()) / denom if denom > 0 else None
    f1 = np.divide(2 * np.diag(cm), true + pred, out=np.zeros(5), where=(true + pred) > 0)
    return {'qwk': qwk, 'macro_f1': float(f1.mean()), 'accuracy': float(np.trace(cm) / n)}


def confusion(y, p):
    return np.bincount(y * 5 + p, minlength=25).reshape(5, 5)


def load_run(root, folder):
    path = folder if folder.is_absolute() else root / folder
    path = path.resolve()
    summaries = [path / 'training_summary_v2.json', path / 'training_summary_v1.json']
    summary_file = next((s for s in summaries if s.is_file()), None)
    require(summary_file is not None, f'{path}: no training_summary_v2.json or training_summary_v1.json (run not finished?).')
    summary = json.loads(summary_file.read_text(encoding='utf-8'))
    require(summary.get('status') == 'TRAINING_COMPLETE' and isinstance(summary.get('best_epoch'), int),
            f'{path}: training summary is not complete.')
    npz_file = path / f'validation_epoch_{summary["best_epoch"]:04d}.npz'
    require(npz_file.is_file(), f'{npz_file} is missing.')
    data = np.load(npz_file, allow_pickle=False)
    order = np.argsort(data['id_codes'])
    config_file = next((c for c in (path / 'training_config_v2.json', path / 'training_config_v1.json') if c.is_file()), None)
    config = json.loads(config_file.read_text(encoding='utf-8')) if config_file else {}
    return {'path': str(path), 'summary_file': summary_file.name, 'version': summary.get('version'),
            'variant': summary.get('variant'), 'scheduler': summary.get('scheduler_name', 'cosine (v1)'),
            'best_epoch': summary['best_epoch'], 'npz': npz_file.name, 'npz_sha256': sha256(npz_file),
            'ids': data['id_codes'][order], 'labels': data['labels'][order].astype(np.int64),
            'predictions': data['predictions'][order].astype(np.int64), 'config': config}


def paired_bootstrap(y, pa, pb, resamples, seed):
    rng = np.random.default_rng(seed); n = len(y)
    diffs = {'qwk': [], 'macro_f1': [], 'accuracy': []}; skipped = 0
    for _ in range(resamples):
        idx = rng.integers(0, n, n)
        ma = metrics_from_confusion(confusion(y[idx], pa[idx])); mb = metrics_from_confusion(confusion(y[idx], pb[idx]))
        if ma['qwk'] is None or mb['qwk'] is None:
            skipped += 1; continue
        for k in diffs:
            diffs[k].append(mb[k] - ma[k])
    return {k: np.asarray(v) for k, v in diffs.items()}, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=PROJECT_ROOT)
    parser.add_argument('--a', type=Path, required=True, help='run folder A (pilot: the cosine run)')
    parser.add_argument('--b', type=Path, required=True, help='run folder B (pilot: the ReduceLROnPlateau run)')
    parser.add_argument('--pilot', action='store_true', help='apply the pre-registered schedule decision rule')
    parser.add_argument('--resamples', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    root = args.root.resolve()
    a, b = load_run(root, args.a), load_run(root, args.b)
    require(np.array_equal(a['ids'], b['ids']), 'The two runs were not validated on the same images.')
    require(np.array_equal(a['labels'], b['labels']), 'Validation labels differ between runs.')
    if args.pilot:
        require(a['version'] == b['version'] == 'training_v2', 'Pilot compares two training_v2 runs.')
        require(a['scheduler'] == 'cosine' and b['scheduler'] == 'plateau', 'Pilot needs A = cosine run and B = plateau run.')
        require(a['variant'] == b['variant'], 'Pilot runs must use the same variant.')
        sa = {k: v for k, v in a['config'].get('settings', {}).items() if k != 'scheduler_name'}
        sb = {k: v for k, v in b['config'].get('settings', {}).items() if k != 'scheduler_name'}
        require(sa == sb and sa, 'Pilot runs differ in settings other than the schedule.')
        ca = dict(a['config'].get('core', {})); cb = dict(b['config'].get('core', {}))
        for c in (ca, cb):
            c.pop('settings', None)
        require(ca == cb, 'Pilot runs differ in data, code, library versions or device type.')
    y = a['labels']
    point_a = metrics_from_confusion(confusion(y, a['predictions']))
    point_b = metrics_from_confusion(confusion(y, b['predictions']))
    diffs, skipped = paired_bootstrap(y, a['predictions'], b['predictions'], args.resamples, args.seed)
    intervals = {}
    for k, v in diffs.items():
        lo, hi = np.percentile(v, [2.5, 97.5])
        intervals[k] = {'point_b_minus_a': point_b[k] - point_a[k], 'ci95': [float(lo), float(hi)],
                        'excludes_zero': bool(lo > 0 or hi < 0)}
    report = {'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
              'method': f'paired bootstrap, {args.resamples} resamples of {len(y)} validation images, seed {args.seed}; '
                        f'percentile 95% interval of B - A; resamples with undefined QWK skipped: {skipped}',
              'a': {k: v for k, v in a.items() if k not in ('ids', 'labels', 'predictions', 'config')} | {'metrics': point_a},
              'b': {k: v for k, v in b.items() if k not in ('ids', 'labels', 'predictions', 'config')} | {'metrics': point_b},
              'b_minus_a': intervals}
    if args.pilot:
        lo = intervals['qwk']['ci95'][0]
        report['decision'] = ('USE ReduceLROnPlateau (B) for all remaining runs' if lo > 0 else
                              'KEEP cosine (A) for all remaining runs')
        report['decision_rule'] = 'B is chosen only if the 95% interval of QWK(B) - QWK(A) lies above 0 (fixed before the pilot).'
    out_dir = root / 'environment/data_audit/training_v2/comparisons'
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / ('compare_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S') + '.json')
    out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'A: {a["path"]}\n   {a["variant"]} | {a["scheduler"]} | best epoch {a["best_epoch"]} | '
          f'QWK {point_a["qwk"]:.4f} | macro-F1 {point_a["macro_f1"]:.4f} | accuracy {point_a["accuracy"]:.4f}')
    print(f'B: {b["path"]}\n   {b["variant"]} | {b["scheduler"]} | best epoch {b["best_epoch"]} | '
          f'QWK {point_b["qwk"]:.4f} | macro-F1 {point_b["macro_f1"]:.4f} | accuracy {point_b["accuracy"]:.4f}')
    for k, v in intervals.items():
        print(f'B - A {k:9s} {v["point_b_minus_a"]:+.4f}  95% CI [{v["ci95"][0]:+.4f}, {v["ci95"][1]:+.4f}]'
              f'{"  (excludes 0)" if v["excludes_zero"] else ""}')
    if args.pilot:
        print(f'\nPILOT DECISION: {report["decision"]}\nRule: {report["decision_rule"]}')
    print(f'Saved: {out}')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except ValueError as exc:
        print(f'COMPARISON STOPPED | {exc}')
        raise SystemExit(1)
