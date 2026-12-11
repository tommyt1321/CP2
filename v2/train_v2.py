r"""CP2 v2 training: the frozen v1 model and data pipeline under the v2 protocol.

Run from the project root (C:\CP2), always naming the learning-rate schedule:

    python v2/train_v2.py --scheduler plateau                       # smoke check (default mode)
    python v2/train_v2.py --scheduler cosine                        # smoke check for the cosine arm
    python v2/train_v2.py --mode train --variant A3 --scheduler plateau
    python v2/train_v2.py --mode train --variant A3 --scheduler cosine
    python v2/train_v2.py --mode train --variant A3 --scheduler plateau --resume environment/data_audit/training_v2/<run>/last.pt
    python v2/train_v2.py --scheduler plateau --synthetic-manifest environment/synthesis_v2/<manifest>.csv     # Exp 2 smoke
    python v2/train_v2.py --mode train --variant A3 --scheduler plateau --synthetic-manifest environment/synthesis_v2/<manifest>.csv

What differs from train_v1.py (the v1 files are imported, never edited):
  * up to 100 epochs; early stopping on the validation weighted loss
    (patience 15, min_delta 0) instead of validation QWK (patience 7, min_delta 1e-4);
  * the kept checkpoint is unchanged: highest validation QWK, macro-F1 breaks ties;
  * --scheduler cosine : CosineAnnealingLR, T_max = epochs (100), eta_min 0, stepped every epoch;
    --scheduler plateau: ReduceLROnPlateau on the validation weighted loss with the PyTorch
                         defaults (factor 0.1, patience 10, relative threshold 1e-4, cooldown 0)
                         and min_lr 1e-7 as a floor;
  * validation_epoch_XXXX.npz also stores logits and softmax probabilities;
  * besides best_epoch_XXXX.pt (highest validation QWK) it keeps lowest_loss_epoch_XXXX.pt (lowest
    validation weighted loss) and records the run's peak GPU memory (allocated and reserved);
  * outputs go to environment/data_audit/training_v2/run_*;
  * boundary-aware SLIC (A1, A3) uses the boundary weight gamma = 50 instead of v1's 2; plain SLIC
    (A0, A2) stays 0. After per-image max normalisation the edges inside the retina are faint, so
    gamma 2 barely changed the superpixels. The weight is stored in every checkpoint and summary.
    The v1 scripts (evaluate_v1, xai_test_v1, idrid_*_v1, the demo) hard-code 2: never run them on
    v2 A1/A3 checkpoints; read 'boundary_weight' from the checkpoint;
  * worker processes prepare the images (augmentation, boundary map, superpixels) while the GPU trains
    (--map-workers, default: CPUs - 1, at most 8; 0 = in the training process as in v1). Same inputs:
    augmentation is seeded per image and epoch, and the smoke checks worker output against the serial
    output bit for bit;
  * --synthetic-manifest (Exp 2, 11 Dec 2026): synthetic images listed in a CSV manifest are added to the TRAINING
    split only (validation and test stay real) and go through the same augmentation, boundary map and superpixels.
    The training loss uses class weights recomputed from the real + synthetic training rows; the validation loss that
    drives early stopping and the plateau schedule keeps the real-only weights, so it means the same as in Exp 1.
    A synthetic run needs a smoke PASS with the same manifest. Without the option, training is exactly Exp 1.
Everything else is v1: split, preprocessing, augmentation, A0-A3 model, AdamW
(1e-5 backbone / 1e-4 new layers, weight decay 1e-4), batch 2 x accumulation 2,
gradient clipping 1.0, float32, train-only class weights, seed 42.

Smoke mode (default) checks the new pieces without reading validation or test
images: schedule and early-stopping arithmetic on fixed loss sequences, the boundary
weight used for the superpixels, worker output against serial output on 16 TRAIN images,
then two real updates per variant on the four accepted TRAIN images with a checkpoint round
trip (model, optimizer, scheduler, RNG). Formal training requires a smoke PASS with the same
settings, scheduler, code, data, versions and device type.
Settings fixed on 8 Dec 2026; boundary weight changed on 9 Dec 2026; worker processes added on 10 Dec 2026;
synthetic training images (Exp 2) added on 11 Dec 2026.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))  # v1 modules live in the project root

import argparse
import contextlib
import copy
from datetime import datetime, timezone
import json
import math
import os
import re
import time
from uuid import uuid4

STARTED = time.perf_counter()
if __name__ == '__main__':
    print('Loading training libraries...', flush=True)
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
import train_v1 as t1

d = t1.d
classifier = t1.classifier
require = t1.require
fingerprint = t1.fingerprint

# ---------------------------------------------------------------- boundary weight (changed 9 Dec 2026)
# train_v1.prepare_microbatch hard-codes the boundary weight: 2.0 for boundary-aware SLIC (A1, A3) and 0 for
# plain SLIC (A0, A2). v2 uses 50 for boundary-aware SLIC; plain SLIC is unchanged.
BOUNDARY_WEIGHT = {'slic': 0.0, 'boundary_slic': 50.0}
V1_BOUNDARY_WEIGHT = {'slic': 0.0, 'boundary_slic': 2.0}


# ---------------------------------------------------------------- image preparation in worker processes (10 Dec 2026)
# Each image's augmentation, boundary map and superpixels run on the CPU and take most of an epoch, so the GPU
# mostly waits (about 3% busy on SACF). Worker processes now prepare the coming images while the GPU trains.
# The model inputs stay the same: augmentation is seeded by (seed, epoch, image id), not by process or order,
# and the smoke checks that worker output equals the serial output bit for bit. --map-workers 0 keeps
# everything in this process, as before.
WORKER_TIMEOUT_SECONDS = 900  # a worker that returns nothing for 15 min stops the run instead of hanging it


class PreparedImages(torch.utils.data.Dataset):
    """One image as the model step needs it: CNN tensor, label, id and superpixel map."""

    def __init__(self, dataset, method):
        require(method in BOUNDARY_WEIGHT, f'Unknown superpixel method: {method}')
        self.dataset, self.method = dataset, method

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]
        # All geometry comes from the exact same augmented RGB as the CNN tensor.
        with torch.no_grad():
            details = t1.bm.boundary_map(sample['rgb'], return_details=True)
            labels = t1.sp.segment_superpixels(details['lab'], details['boundary'][0],
                                               boundary_weight=BOUNDARY_WEIGHT[self.method])['labels']
        # NumPy arrays go back through a pipe, so no shared-memory files are needed.
        return {'index': index, 'cnn': sample['cnn'].numpy(), 'label': sample['label'],
                'id_code': sample['id_code'], 'map': labels}


def assemble(items, device):
    """The batch the model step uses, from prepared images in batch order."""
    cnn = torch.stack([torch.from_numpy(s['cnn']) for s in items]).to(device)
    labels = torch.tensor([s['label'] for s in items], dtype=torch.long, device=device)
    return {'cnn': cnn, 'labels': labels, 'maps': [s['map'] for s in items], 'ids': [s['id_code'] for s in items]}


_FEED = None  # the WorkerFeed of the pass in progress, if any


def prepare_microbatch(dataset, indices, method, device):
    """train_v1.prepare_microbatch with the v2 boundary weight. While worker processes run for this dataset,
    the batch comes from them; otherwise it is prepared here with the same steps."""
    if _FEED is not None and _FEED.dataset is dataset:
        return assemble(_FEED.items(indices, method), device)
    prepared = PreparedImages(dataset, method)
    return assemble([prepared[i] for i in indices], device)


# train_v1.train_group looks prepare_microbatch up in train_v1's namespace at call time, so this one
# assignment gives the training updates the v2 weight without editing the v1 file; validation below
# calls the v2 function directly. The smoke check verifies both.
t1.prepare_microbatch = prepare_microbatch


def microbatches(groups, batch_size):
    """The microbatches train_v1.train_group forms from each optimizer-update group, in order."""
    return [list(group[s:s + batch_size]) for group in groups for s in range(0, len(group), batch_size)]


def validation_batches(n, batch_size):
    """The batches evaluate() forms, in order."""
    return [list(range(s, min(s + batch_size, n))) for s in range(0, n, batch_size)]


def keep_items(items):
    """Collate function: keep the prepared images as a list in batch order."""
    return items


def default_workers():
    """CPUs this job may use, minus one for the training loop; at most 8."""
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    return max(0, min(8, cpus - 1))


class WorkerFeed:
    """Worker processes prepare the batches of one pass (a training epoch or a validation pass) in the order the
    loop asks for them; items() hands them over one batch at a time and checks the order."""

    def __init__(self, dataset, method, batches, workers):
        self.dataset, self.method, self.batches, self.position = dataset, method, [list(b) for b in batches], 0
        start = 'fork' if 'fork' in torch.multiprocessing.get_all_start_methods() else None  # Windows: spawn
        loader = torch.utils.data.DataLoader(
            PreparedImages(dataset, method), batch_sampler=self.batches, num_workers=workers,
            collate_fn=keep_items, multiprocessing_context=start, timeout=WORKER_TIMEOUT_SECONDS,
            generator=torch.Generator().manual_seed(0))  # own generator: the global CPU RNG is not touched
        self.iterator = iter(loader)

    def items(self, indices, method):
        require(method == self.method and self.position < len(self.batches) and
                list(indices) == self.batches[self.position], 'Worker batches are out of order.')
        expected = self.batches[self.position]
        items = next(self.iterator); self.position += 1
        require([s['index'] for s in items] == expected and
                [s['id_code'] for s in items] == [self.dataset.rows[i]['id_code'] for i in expected],
                'Worker processes returned other images.')
        return items

    def close(self):
        self.iterator = None  # ends the worker processes


@contextlib.contextmanager
def worker_feed(dataset, method, batches, workers):
    """Run one pass with worker processes (workers > 0) or in this process (workers = 0)."""
    global _FEED
    if workers == 0:
        yield None
        return
    require(_FEED is None, 'Only one worker feed may run at a time.')
    feed = WorkerFeed(dataset, method, batches, workers)
    _FEED = feed
    try:
        yield feed
        require(feed.position == len(feed.batches), 'Not every prepared batch was used.')
    finally:
        _FEED = None
        feed.close()


# ---------------------------------------------------------------- synthetic training images (Exp 2, 11 Dec 2026)
# Synthetic images are listed in a CSV manifest (one row per image) and added to the TRAINING split only. The
# training loss uses class weights from the real + synthetic training rows (classifier_v1.training_class_weights,
# unchanged), so the added images are not counted twice. The validation loss that drives early stopping and the
# plateau schedule keeps the real-only weights: with weights that change with the training set, the same model would
# get a different monitored loss in Exp 1 and Exp 2, and the stopping decisions could not be compared.
SYNTHETIC_COLUMNS = ('id_code', 'diagnosis', 'split', 'source', 'output_path', 'output_sha256')
SYNTHETIC_ID = re.compile(r'syn_[0-9a-z_]+')             # APTOS IDs are 12 hex characters, so these cannot collide
SYNTHETIC_FOLDER = Path('environment/synthesis_v2')      # the manifest and every synthetic image must be inside


def load_synthetic(root, manifest, project):
    """Checked synthetic training rows of a manifest, and a record of them for the run configuration."""
    root = Path(root).resolve(); folder = (root / SYNTHETIC_FOLDER).resolve()
    path = (manifest if manifest.is_absolute() else root / manifest).resolve()
    require(path.is_file() and folder in path.parents, f'The synthetic manifest must be a file inside {SYNTHETIC_FOLDER}: {path}')
    rows = d.read_csv(path)
    require(len(rows) > 0 and set(SYNTHETIC_COLUMNS) <= set(rows[0]),
            'The synthetic manifest needs the columns ' + ', '.join(SYNTHETIC_COLUMNS) + '.')
    real_ids = {r['id_code'] for split in project['rows'].values() for r in split}
    real_files = {p['output_sha256'] for p in project['processed'].values()}
    out, names, files = [], set(), set()
    for r in rows:
        name = r['id_code']
        require(SYNTHETIC_ID.fullmatch(name) is not None and name not in real_ids and name not in names,
                f'{name}: a synthetic ID must look like syn_..., be unique and differ from every APTOS ID.')
        require(r['split'] == 'train' and r['source'] == 'synthetic',
                f'{name}: synthetic images can only be training rows (split train, source synthetic).')
        require(r['diagnosis'] in ('0', '1', '2', '3', '4'), f'{name}: invalid grade {r["diagnosis"]!r}.')
        file = (root / r['output_path']).resolve()
        require(folder in file.parents and file.suffix == '.png' and file.is_file(),
                f'{name}: the image must be a PNG file inside {SYNTHETIC_FOLDER}.')
        digest = d.sha256(file)
        require(digest == r['output_sha256'], f'{name}: the image differs from its manifest hash.')
        require(digest not in real_files and digest not in files, f'{name}: the same file as a real image or another synthetic image.')
        with Image.open(file) as image:
            require(image.mode == 'RGB' and image.size == (d.SIZE, d.SIZE),
                    f'{name}: expected an RGB {d.SIZE} x {d.SIZE} image; got {image.mode} {image.size}.')
        names.add(name); files.add(digest)
        out.append({'id_code': name, 'diagnosis': r['diagnosis'], 'split': 'train', 'source': 'synthetic',
                    'path': file, 'output_sha256': digest})
    out.sort(key=lambda r: r['id_code'])
    record = {'manifest': path.relative_to(root).as_posix(), 'manifest_sha256': d.sha256(path), 'images': len(out),
              'counts_by_grade': [sum(r['diagnosis'] == str(g) for r in out) for g in range(5)],
              'images_sha256': fingerprint([[r['id_code'], r['output_sha256']] for r in out])}
    return out, record


class TrainingImages(d.AptosDataset):
    """The training split of dataset_v1.AptosDataset followed by the synthetic training images, if any. A synthetic
    image is read from its own file and, like a real one, checked against its hash on every read."""

    def __init__(self, project, synthetic, seed, verify_file_hash=True):
        super().__init__(project, 'train', seed=seed, verify_file_hash=verify_file_hash)
        self.synthetic = {r['id_code']: r for r in synthetic}
        self.rows = list(self.rows) + list(synthetic)

    def read_image(self, image_id):
        row = self.synthetic.get(image_id)
        if row is None:
            return super().read_image(image_id)
        if self.verify_file_hash:
            require(d.sha256(row['path']) == row['output_sha256'], f'{image_id}: synthetic PNG differs from its manifest hash.')
        with Image.open(row['path']) as source:
            source.load()
            require(source.mode == 'RGB' and source.size == (d.SIZE, d.SIZE), f'{image_id}: expected an RGB {d.SIZE} x {d.SIZE} PNG.')
            return source.copy()


def resume_manifest(root, resume, manifest):
    """The synthetic manifest of a run being resumed: the one in its configuration (none for an Exp 1 run). A manifest
    given on the command line must be the same file."""
    if resume is None:
        return manifest
    config_path = (resume if resume.is_absolute() else root / resume).resolve().parent / 'training_config_v2.json'
    if not config_path.is_file():
        return manifest                                  # the resume checks in main() report the missing run
    config = json.loads(config_path.read_text(encoding='utf-8'))
    stored = (config.get('synthetic_training_images') or {}).get('manifest')
    if manifest is not None:
        given = (manifest if manifest.is_absolute() else root / manifest).resolve()
        require(stored is not None and given == (root / stored).resolve(),
                'The resumed run was trained with another synthetic manifest (or none).')
    return Path(stored) if stored is not None else None


VERSION = 'training_v2'
SCHEDULERS = ('cosine', 'plateau')
SETTINGS = {k: v for k, v in t1.SETTINGS.items() if k not in ('min_qwk_delta',)}
SETTINGS.update({
    'boundary_weight': dict(BOUNDARY_WEIGHT),
    'boundary_weight_change': 'v2, 9 Dec 2026: boundary-aware SLIC (A1, A3) uses gamma 50 instead of 2; plain '
                              'SLIC (A0, A2) stays 0. After per-image max normalisation the interior edges are '
                              'faint (99th percentile 0.17-0.19), so gamma 2 barely changed the superpixels; on '
                              '100 training images gamma 50 gave 94% of the largest edge-adherence gain (gamma 2: '
                              '25%) for a 7.4% loss of shape regularity',
    'image_preparation': 'v2, 10 Dec 2026: augmentation, boundary map and superpixels in worker processes '
                         '(--map-workers; default CPUs - 1, at most 8; 0 = in the training process) while the GPU '
                         'trains; inputs unchanged (augmentation seeded by seed, epoch and image id); the smoke '
                         'checks worker output against the serial output bit for bit',
    'epochs': 100, 'patience': 15, 'min_loss_delta': 0.0, 'scheduler_name': None,
    'cosine': {'T_max': 'epochs', 'eta_min': 0.0, 'step': 'once after each training epoch'},
    'plateau': {'monitor': 'validation weighted loss', 'mode': 'min', 'factor': 0.1, 'patience': 10,
                'threshold': 1e-4, 'threshold_mode': 'rel', 'cooldown': 0, 'min_lr': 1e-7, 'eps': 1e-8,
                'step': 'once after each validation, with the validation weighted loss'},
    'scheduler': 'chosen per run: cosine or plateau (see scheduler_name)',
    'early_stopping': 'stop when the validation weighted loss has not fallen below its best value '
                      '(min_delta 0) for 15 consecutive epochs; QWK does not affect stopping',
    'selection': 'strictly highest validation QWK; numerical QWK tie uses higher macro-F1 (unchanged from v1)',
    'validation_outputs': 'id_codes, labels, predictions, logits, probabilities per epoch',
    'checkpoints': 'best_epoch_XXXX.pt (highest validation QWK, the evaluated model), lowest_loss_epoch_XXXX.pt '
                   '(lowest validation weighted loss, kept for later analysis), last.pt (resume)',
    'gpu_memory_record': 'peak torch.cuda.max_memory_allocated and max_memory_reserved in MiB, maximum over '
                         'every process of the run (resumes included); per epoch in the history and in the summary',
    'protocol_change': 'v2, fixed 8 Dec 2026 after the A3 pilot: early stopping on the validation weighted '
                       'loss, patience 15, max 100 epochs - in v1 the best validation QWK came 6-11 epochs '
                       'after the loss minimum, and replaying the v1 logs, patience 15 kept every best '
                       'checkpoint while patience 10 lost the A0 one; ReduceLROnPlateau on the same loss with '
                       'the PyTorch defaults (factor 0.1, patience 10: the reduction comes after the 11th '
                       'non-improving epoch, a cooldown before the stop at 15) and min_lr 1e-7 as a floor',
})
SOURCES = {**t1.SOURCES,
    'plateau_api': 'https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html',
    'plateau_precedent': 'Consistent precedent only, not the reason for our values: '
                         'Akter et al. (2025): ReduceLROnPlateau on validation loss (factor 0.1, patience 7, '
                         'min_lr 1e-7) with early stopping on validation loss (patience 15); PMC12680365 Table 3',
    'boundary_weight_precedent': 'Consistent precedent only, not the reason for our value: SCALP sets gamma = 50 '
                                 '(Giraud et al., 2018, Computer Vision and Image Understanding 170:1-13, Eq. 7, '
                                 'section 3.1.3; public code https://github.com/rgiraud/scalp), also run by '
                                 'Barcelos et al. (2024), ACM Computing Surveys 56(8)',
}


# ---------------------------------------------------------------- optimiser and schedule
def make_optimizer(model, cfg):
    """Parameter groups and AdamW exactly as train_v1.make_optimizer; schedule chosen by cfg."""
    grouped = {name: [] for name in ('backbone_decay', 'backbone_no_decay', 'new_decay', 'new_no_decay')}
    for name, p in model.named_parameters():
        require(p.requires_grad, f'Unexpected frozen neural parameter: {name}')
        prefix = 'backbone' if name.startswith('regional.backbone.') else 'new'
        decay = p.ndim > 1 and not name.endswith('.bias') and name != 'preparer.cls_token'
        grouped[prefix + ('_decay' if decay else '_no_decay')].append(p)
    groups = []
    for name, params in grouped.items():
        if params:
            groups.append({'params': params, 'name': name,
                           'lr': cfg['backbone_lr'] if name.startswith('backbone') else cfg['new_lr'],
                           'weight_decay': cfg['weight_decay'] if name.endswith('_decay') and not name.endswith('_no_decay') else 0.})
    ids = [id(p) for g in groups for p in g['params']]
    require(len(ids) == len(set(ids)) == len(list(model.parameters())), 'Optimizer parameter coverage/duplication error.')
    optimizer = torch.optim.AdamW(groups, betas=tuple(cfg['adam_betas']), eps=cfg['adam_eps'], foreach=False)
    return optimizer, make_scheduler(optimizer, cfg)


def make_scheduler(optimizer, cfg):
    name = cfg['scheduler_name']
    require(name in SCHEDULERS, 'Scheduler must be cosine or plateau.')
    if name == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg['epochs'], eta_min=cfg['cosine']['eta_min'])
    p = cfg['plateau']
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode=p['mode'], factor=p['factor'], patience=p['patience'], threshold=p['threshold'],
        threshold_mode=p['threshold_mode'], cooldown=p['cooldown'], min_lr=p['min_lr'], eps=p['eps'])


def step_after_training(scheduler, cfg):
    """Cosine moves once per epoch, at the same point as v1 (after the training pass)."""
    if cfg['scheduler_name'] == 'cosine':
        scheduler.step()


def step_after_validation(scheduler, validation_loss, cfg):
    """ReduceLROnPlateau sees the validation weighted loss once per epoch."""
    if cfg['scheduler_name'] == 'plateau':
        scheduler.step(validation_loss)


# ---------------------------------------------------------------- selection and stopping
def new_state():
    return {'best': None, 'best_epoch': None, 'best_val_loss': None, 'best_loss_epoch': None,
            'bad_epochs': 0, 'lr_reductions': 0, 'history': [],
            'best_checkpoint_file': None, 'best_checkpoint_sha256': None,
            'lowest_loss_checkpoint_file': None, 'lowest_loss_checkpoint_sha256': None,
            'cuda_peak_allocated_mib': None, 'cuda_peak_reserved_mib': None}


def update_selection(state, metrics, epoch, cfg):
    """One epoch of bookkeeping. Returns (keep this epoch as best checkpoint, stop now).

    Checkpoint: highest validation QWK, macro-F1 tie-break (train_v1.is_better).
    Stopping: validation weighted loss must fall below its best by more than
    min_delta (0); otherwise the bad-epoch counter grows; stop at `patience`.
    """
    loss = metrics.get('weighted_loss')
    require(loss is not None and math.isfinite(loss), 'Undefined/nonfinite validation loss.')
    best_update = t1.is_better(metrics, state['best'], cfg)
    if state['best_val_loss'] is None or loss < state['best_val_loss'] - cfg['min_loss_delta']:
        state['best_val_loss'] = loss; state['best_loss_epoch'] = epoch; state['bad_epochs'] = 0
    else:
        state['bad_epochs'] += 1
    if best_update:
        state['best'] = metrics; state['best_epoch'] = epoch
    return best_update, state['bad_epochs'] >= cfg['patience']


# ---------------------------------------------------------------- validation
def evaluate(model, dataset, weights, batch_size, device, progress=None):
    """train_v1.evaluate plus logits and softmax probabilities (validation only), with the v2 boundary weight."""
    require(dataset.split == 'validation', 'Formal evaluation uses validation only; test is not supported.')
    model.eval(); cm = np.zeros((5, 5), dtype=np.int64); numerator = denominator = 0.
    ids, targets, predictions, logits_all = [], [], [], []
    with torch.no_grad():
        for indices in validation_batches(len(dataset), batch_size):
            batch = prepare_microbatch(dataset, indices, model.superpixel_method, device)
            logits = model(batch['cnn'], batch['maps'], segmentation_method=model.superpixel_method)['logits']
            num = F.cross_entropy(logits, batch['labels'], weight=weights, reduction='sum')
            require(bool(torch.isfinite(num)), 'Nonfinite validation loss.')
            numerator += float(num); denominator += float(weights[batch['labels']].sum())
            y = batch['labels'].cpu().numpy(); p = logits.argmax(-1).cpu().numpy()
            np.add.at(cm, (y, p), 1); ids.extend(batch['ids']); targets.extend(y.tolist()); predictions.extend(p.tolist())
            logits_all.append(logits.detach().double().cpu())
            if progress: progress.done += len(indices)
    result = t1.metrics_from_confusion(cm); result['weighted_loss'] = numerator / denominator
    logits_all = torch.cat(logits_all)
    return result, {'id_codes': np.asarray(ids), 'labels': np.asarray(targets, dtype=np.int64),
                    'predictions': np.asarray(predictions, dtype=np.int64),
                    'logits': logits_all.numpy(), 'probabilities': torch.softmax(logits_all, -1).numpy()}


# ---------------------------------------------------------------- checkpoints
def checkpoint_payload(model, optimizer, scheduler, signature, kind, epoch, global_step, state, cfg):
    return {'version': VERSION, 'kind': kind, 'signature': signature, 'variant': model.variant,
            'boundary_weight': BOUNDARY_WEIGHT[model.superpixel_method],
            'scheduler_name': cfg['scheduler_name'], 'epoch_completed': epoch, 'global_step': global_step,
            'model': t1.cpu_tree(model.state_dict()), 'optimizer': t1.cpu_tree(optimizer.state_dict()),
            'scheduler': t1.cpu_tree(scheduler.state_dict()), 'rng': t1.rng_state(),
            'selection_state': copy.deepcopy(state)}


def load_checkpoint(path, model, optimizer, scheduler, signature, kind, cfg):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    require(payload.get('version') == VERSION and payload.get('kind') == kind and
            payload.get('signature') == signature and payload.get('variant') == model.variant and
            payload.get('boundary_weight') == BOUNDARY_WEIGHT[model.superpixel_method] and
            payload.get('scheduler_name') == cfg['scheduler_name'],
            'Checkpoint kind/variant/boundary weight/scheduler/settings/data/code/environment differs; '
            'smoke cannot resume formal training.')
    model.load_state_dict(payload['model'], strict=True)
    scheduler.load_state_dict(payload['scheduler']); optimizer.load_state_dict(payload['optimizer'])
    t1.restore_rng(payload['rng'])
    return payload


# ---------------------------------------------------------------- arithmetic checks (no images)
def plateau_reference(losses, base_lrs, p):
    """Independent re-implementation of ReduceLROnPlateau (mode min, relative threshold, cooldown 0)."""
    lrs = list(base_lrs); best = math.inf; bad = 0; out = []
    for loss in losses:
        if loss < best * (1 - p['threshold']):
            best = loss; bad = 0
        else:
            bad += 1
        if bad > p['patience']:
            for i, lr in enumerate(lrs):
                new = max(lr * p['factor'], p['min_lr'])
                if lr - new > p['eps']:
                    lrs[i] = new
            bad = 0
        out.append(list(lrs))
    return out


def schedule_and_stopping_checks(cfg):
    def tiny(scheduler_name):
        a = torch.nn.Parameter(torch.zeros(1)); b = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.AdamW([{'params': [a], 'lr': cfg['backbone_lr'], 'name': 'backbone_decay'},
                                 {'params': [b], 'lr': cfg['new_lr'], 'name': 'new_decay'}])
        sch = make_scheduler(opt, {**cfg, 'scheduler_name': scheduler_name})
        opt.step()  # no gradients, so nothing changes; after the scheduler exists, so PyTorch's step-order check sees it
        return opt, sch

    # 1) ReduceLROnPlateau against the reference, through the minimum LR, with a mid-run state round trip.
    losses = [1.0, 0.95, 0.9, 0.9, 0.91, 0.9, 0.905, 0.92, 0.85] + [0.85] * 120
    expected = plateau_reference(losses, [cfg['backbone_lr'], cfg['new_lr']], cfg['plateau'])
    opt, sch = tiny('plateau'); got = []
    for i, loss in enumerate(losses):
        sch.step(loss); got.append([g['lr'] for g in opt.param_groups])
        if i == 30:
            saved_o, saved_s = copy.deepcopy(opt.state_dict()), copy.deepcopy(sch.state_dict())
            opt, sch = tiny('plateau'); sch.load_state_dict(saved_s); opt.load_state_dict(saved_o)
    for e, (x, y) in enumerate(zip(got, expected)):
        require(all(math.isclose(u, v, rel_tol=1e-12, abs_tol=1e-18) for u, v in zip(x, y)),
                f'ReduceLROnPlateau differs from the reference at step {e + 1}.')
    # First reduction after exactly patience + 1 non-improving steps, by `factor` (best at step 2).
    p = cfg['plateau']; opt, sch = tiny('plateau'); first_cut = None
    for step, loss in enumerate([1.0, 0.9] + [0.9] * (p['patience'] + 1), start=1):
        sch.step(loss)
        if first_cut is None and opt.param_groups[0]['lr'] < cfg['backbone_lr']:
            first_cut = step
    require(first_cut == p['patience'] + 3,
            f"First LR reduction expected after step {p['patience'] + 3} (best at 2, then patience + 1 bad), got {first_cut}.")
    require(all(math.isclose(g['lr'], max(base * p['factor'], p['min_lr']), rel_tol=1e-12)
                for g, base in zip(opt.param_groups, (cfg['backbone_lr'], cfg['new_lr']))),
            'First LR reduction did not multiply the rates by factor.')
    # Floor reached and never crossed. With factor 0.1 the rate lands on min_lr only up to rounding
    # (1e-5 * 0.1 * 0.1 is not exactly 1e-7), and PyTorch then skips the last change because it is below eps.
    floor = cfg['plateau']['min_lr']
    require(all(math.isclose(min(r[i] for r in got), floor, rel_tol=1e-9, abs_tol=0.0) for i in (0, 1)) and
            all(lr >= floor * (1 - 1e-12) for r in got for lr in r), 'Minimum LR floor was not reached/kept.')

    # 2) Cosine: T_max = epochs, eta_min 0, with a mid-run state round trip.
    opt, sch = tiny('cosine')
    for e in range(1, cfg['epochs'] + 1):
        sch.step()
        for g, base in zip(opt.param_groups, (cfg['backbone_lr'], cfg['new_lr'])):
            ref = base * (1 + math.cos(math.pi * e / cfg['epochs'])) / 2
            require(math.isclose(g['lr'], ref, rel_tol=1e-9, abs_tol=1e-15), f'Cosine LR differs at epoch {e}.')
        if e == 37:
            saved_o, saved_s = copy.deepcopy(opt.state_dict()), copy.deepcopy(sch.state_dict())
            opt, sch = tiny('cosine'); sch.load_state_dict(saved_s); opt.load_state_dict(saved_o)

    # 3) Early stopping on validation loss and checkpoint on QWK are independent.
    tail = [0.70, 0.71, 0.72, 0.70, 0.75, 0.76, 0.80, 0.79, 0.78, 0.81, 0.70]
    tail += [0.72] * max(0, cfg['patience'] + 1 - len(tail))  # long enough for any patience
    loss_seq = [1.0, 0.9, 0.8, 0.75, 0.74, 0.74, 0.73, 0.70] + tail
    qwk_seq = [0.70, 0.80, 0.86, 0.84, 0.85, 0.83, 0.85, 0.84] + [0.84] * len(tail)
    state = new_state(); stop_epoch = None; best_epochs = []
    for epoch, (loss, q) in enumerate(zip(loss_seq, qwk_seq), start=1):
        best, stop = update_selection(state, {'qwk': q, 'macro_f1': 0.5, 'weighted_loss': loss}, epoch, cfg)
        if best: best_epochs.append(epoch)
        if stop: stop_epoch = epoch; break
    require(state['best_loss_epoch'] == 8 and stop_epoch == 8 + cfg['patience'],
            f'Early stopping should stop at epoch {8 + cfg["patience"]} (equal loss is not an improvement); got {stop_epoch}.')
    require(state['best_epoch'] == 3 and best_epochs == [1, 2, 3], 'Checkpoint must follow QWK, not loss.')
    tie = new_state()
    update_selection(tie, {'qwk': 0.8, 'macro_f1': 0.4, 'weighted_loss': 1.0}, 1, cfg)
    kept, _ = update_selection(tie, {'qwk': 0.8, 'macro_f1': 0.5, 'weighted_loss': 1.1}, 2, cfg)
    require(kept and tie['best_epoch'] == 2, 'Macro-F1 tie-break on equal QWK failed.')
    return {'plateau_matches_reference_through_min_lr_with_state_roundtrip': True,
            'plateau_first_reduction_after_patience_plus_1_bad_epochs': True,
            'cosine_matches_formula_T_max_epochs_with_state_roundtrip': True,
            'early_stopping_on_validation_loss_min_delta_0': True,
            'checkpoint_on_QWK_independent_of_stopping': True, 'macro_f1_tie_break': True}


# ---------------------------------------------------------------- context and run lookup
def load_context(root, chosen, cfg, device):
    """train_v1.load_context (same checks on data, accepted classifier run and code) plus this file's hash."""
    project, weights, ids, provenance = t1.load_context(root, chosen, cfg, device)
    provenance['core']['code_sha256'][Path(__file__).name] = d.sha256(Path(__file__))
    provenance['core_fingerprint'] = fingerprint(provenance['core'])
    provenance['sources'] = SOURCES
    return project, weights, ids, provenance


def add_synthetic(root, manifest, project, weights, provenance, device):
    """Exp 2: the synthetic training images of a manifest and the training class weights from real + synthetic rows.
    The manifest record joins the core of the provenance, so a run needs a smoke with the same manifest. Without a
    manifest: no synthetic images and the training weights are the real-only weights (Exp 1)."""
    if manifest is None:
        return weights, []
    synthetic, record = load_synthetic(root, manifest, project)
    combined, counts = classifier.training_class_weights(project['rows']['train'] + synthetic)
    record.update(train_class_counts=counts.tolist(), train_class_weights=combined.tolist(),
                  monitor_class_weights=weights.tolist())
    provenance['core']['synthetic_training_images'] = record
    provenance['synthetic_training_images'] = record
    provenance['core_fingerprint'] = fingerprint(provenance['core'])
    return combined.to(device), synthetic


def find_smoke_run(root, chosen, core_fingerprint, workers):
    """Latest smoke PASS with the same core fingerprint; with worker processes it must also have passed the worker check."""
    folder = root / 'environment/data_audit' / VERSION
    if chosen is not None:
        candidates = [chosen if chosen.is_absolute() else root / chosen]
    else:
        candidates = sorted((p for p in folder.glob('run_*') if p.is_dir()), reverse=True)
    for path in candidates:
        summary = path / 'smoke_summary_v2.json'
        if summary.is_file():
            data = json.loads(summary.read_text(encoding='utf-8'))
            if (data.get('status') == 'TECHNICAL_PASS_AWAITING_USER_SUMMARY_REVIEW' and data.get('core_fingerprint') == core_fingerprint
                    and (workers == 0 or data.get('checks', {}).get('worker_output_matches_serial') is True)):
                return path.resolve()
    raise ValueError('A matching v2 smoke PASS is required for these settings, scheduler, code, data, versions and device '
                     '(and, with worker processes, a smoke that ran with worker processes). '
                     'Run: python v2/train_v2.py --scheduler <same scheduler>')


# ---------------------------------------------------------------- smoke
def boundary_weight_check(project, ids, cfg):
    """The v2 weight reaches every superpixel map (the four accepted TRAIN images, epoch-0 augmentation)."""
    require(t1.prepare_microbatch is prepare_microbatch, 'train_v1.prepare_microbatch is not the v2 version.')
    lookup = {r['id_code']: r for r in project['rows']['train']}
    dataset = d.AptosDataset(project, 'train', seed=cfg['seed'], verify_file_hash=True)
    dataset.rows = [lookup[i] for i in ids]  # local dataset view only; project/split CSV unchanged
    dataset.set_epoch(0); cpu = torch.device('cpu'); differs = 0
    for index in range(len(ids)):
        details = t1.bm.boundary_map(dataset[index]['rgb'], return_details=True)
        maps = {}
        for method, weight in BOUNDARY_WEIGHT.items():
            maps[method] = torch.as_tensor(prepare_microbatch(dataset, [index], method, cpu)['maps'][0])
            expected = t1.sp.segment_superpixels(details['lab'], details['boundary'][0], boundary_weight=weight)['labels']
            require(torch.equal(maps[method], torch.as_tensor(expected)),
                    f'{method}: superpixels do not match boundary weight {weight}.')
        v1 = t1.sp.segment_superpixels(details['lab'], details['boundary'][0],
                                       boundary_weight=V1_BOUNDARY_WEIGHT['boundary_slic'])['labels']
        differs += int(not torch.equal(maps['boundary_slic'], torch.as_tensor(v1)))
    require(differs > 0, 'Boundary weight 50 gave the same superpixels as weight 2 on all four images.')
    return {'boundary_weight_v2': dict(BOUNDARY_WEIGHT), 'train_v1_prepare_microbatch_is_v2': True,
            'superpixels_match_v2_boundary_weight': True,
            'boundary_slic_maps_differ_from_v1_weight': f'{differs}/{len(ids)}'}


def same_item(a, b):
    """Two prepared images are identical: index, label, id, and the CNN tensor and superpixel map bit for bit."""
    arrays = ((np.asarray(a['cnn']), np.asarray(b['cnn'])), (np.asarray(a['map']), np.asarray(b['map'])))
    return (a['index'] == b['index'] and a['label'] == b['label'] and a['id_code'] == b['id_code'] and
            all(x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes() for x, y in arrays))


def worker_check(project, ids, cfg, workers):
    """Worker output equals the serial output bit for bit (CNN tensor, label, id, superpixel map) for both
    superpixel methods, with augmentation (epochs 0 and 1) and without it (the validation preprocessing).
    TRAIN images only: the four accepted images and the next 12 of the epoch-0 training order. The workers
    use 1 CPU thread each, this process up to 4, so this also checks that the thread count does not matter."""
    if workers == 0:
        return {'map_workers': 0, 'worker_output_matches_serial': 'not checked: images prepared in this process'}
    rows = project['rows']['train']; lookup = {r['id_code']: r for r in rows}
    order = [rows[i]['id_code'] for group in t1.index_groups(len(rows), 4, cfg['seed'], 0) for i in group]
    chosen = list(ids) + [i for i in order if i not in ids][:12]
    compared = 0
    for augmented in (True, False):
        dataset = d.AptosDataset(project, 'train', seed=cfg['seed'], verify_file_hash=True)
        dataset.rows = [lookup[i] for i in chosen]  # local dataset view only; project/split CSV unchanged
        if not augmented:
            dataset.augment = None  # the validation preprocessing, applied to TRAIN images
        for epoch in ((0, 1) if augmented else (0,)):
            dataset.set_epoch(epoch)
            for method in BOUNDARY_WEIGHT:
                serial = PreparedImages(dataset, method)
                batches = validation_batches(len(chosen), cfg['batch_size'])
                with worker_feed(dataset, method, batches, workers) as feed:
                    for batch in batches:
                        for item in feed.items(batch, method):
                            require(same_item(item, serial[item['index']]),
                                    f"{item['id_code']} ({method}, epoch {epoch}, augmented {augmented}): "
                                    'worker output differs from the serial output.')
                            compared += 1
    return {'map_workers': workers, 'worker_output_matches_serial': True, 'worker_check_images': len(chosen),
            'worker_check_items': compared}


def synthetic_check(project, synthetic, ids, cfg, workers, weights, train_weights):
    """Synthetic images in the training path, next to the four accepted real images: labels and order, hash checks on
    every read, augmentation active (epochs 0 and 1 differ), worker output equal to the serial output bit for bit for
    both superpixel methods, and the class-weight arithmetic (training: real + synthetic rows; monitor: real rows)."""
    by_grade = {}
    for r in synthetic:
        by_grade.setdefault(r['diagnosis'], []).append(r)
    chosen = [r for g in sorted(by_grade) for r in by_grade[g][:2]]          # first two of every grade
    lookup = {r['id_code']: r for r in project['rows']['train']}
    dataset = TrainingImages(project, chosen, cfg['seed'], verify_file_hash=True)
    dataset.rows = [lookup[i] for i in ids] + chosen                          # local view only
    compared = 0
    for epoch in (0, 1):
        dataset.set_epoch(epoch)
        for method in BOUNDARY_WEIGHT:
            serial = PreparedImages(dataset, method)
            batches = validation_batches(len(dataset.rows), cfg['batch_size'])
            with worker_feed(dataset, method, batches, workers) as feed:
                for batch in batches:
                    items = feed.items(batch, method) if feed is not None else [serial[i] for i in batch]
                    for item in items:
                        row = dataset.rows[item['index']]
                        require(item['label'] == int(row['diagnosis']) and item['id_code'] == row['id_code'],
                                f"{row['id_code']}: label or order differs.")
                        if feed is not None:
                            require(same_item(item, serial[item['index']]),
                                    f"{item['id_code']} ({method}, epoch {epoch}): worker output differs from the serial output.")
                        compared += 1
    for i in range(len(ids), len(dataset.rows)):
        dataset.set_epoch(0); first = dataset[i]['rgb']
        dataset.set_epoch(1); second = dataset[i]['rgb']
        require(not torch.equal(first, second), f"{dataset.rows[i]['id_code']}: augmentation did not change the image.")
    def expected(rows):
        counts = torch.tensor([sum(r['diagnosis'] == str(g) for r in rows) for g in range(5)], dtype=torch.long)
        return (len(rows) / (5 * counts.double())).float()
    require(torch.equal(train_weights.cpu(), expected(project['rows']['train'] + synthetic)),
            'Training class weights differ from the real + synthetic training counts.')
    require(torch.equal(weights.cpu(), expected(project['rows']['train'])), 'Monitor weights differ from the real-only weights.')
    return {'synthetic_images': len(synthetic),
            'synthetic_counts_by_grade': [sum(r['diagnosis'] == str(g) for r in synthetic) for g in range(5)],
            'synthetic_check_images': len(chosen), 'synthetic_check_items': compared,
            'synthetic_worker_output_matches_serial': True if workers else 'not checked: images prepared in this process',
            'synthetic_augmentation_active': True, 'synthetic_labels_match_manifest': True,
            'train_class_weights_real_plus_synthetic': train_weights.cpu().tolist(),
            'monitor_class_weights_real_only': weights.cpu().tolist()}


def smoke_check(project, weights, train_weights, ids, provenance, cfg, device, output, progress, workers, synthetic):
    checks = t1.technical_checks(cfg); checks.update(schedule_and_stopping_checks(cfg))
    checks.update(boundary_weight_check(project, ids, cfg))
    progress.reset('SMOKE worker processes vs serial preparation', 1)
    worker = worker_check(project, ids, cfg, workers); checks.update(worker); results = {}
    if synthetic:
        progress.reset('SMOKE synthetic training images', 1)
        checks.update(synthetic_check(project, synthetic, ids, cfg, workers, weights, train_weights))
    lookup = {r['id_code']: r for r in project['rows']['train']}
    for variant in classifier.ABLATIONS:
        t1.seed_runtime(cfg['seed'])
        dataset = d.AptosDataset(project, 'train', seed=cfg['seed'], verify_file_hash=True)
        dataset.rows = [lookup[i] for i in ids]  # local dataset view only; project/split CSV unchanged
        progress.reset(f'SMOKE {variant}: loading trainable model', 4)
        model = classifier.RegionalDRModel(variant, seed=cfg['seed']).to(device)
        optimizer, scheduler = make_optimizer(model, cfg)
        signature = fingerprint({'core': provenance['core_fingerprint'], 'variant': variant})
        steps = []; checkpoint = output / f'{variant}_smoke.pt'
        for epoch in range(2):
            progress.reset(f'SMOKE {variant} update {epoch + 1}/2', 4)
            dataset.set_epoch(epoch); model.train()
            before = t1.cpu_tree(model.state_dict())
            indices = t1.index_groups(4, 4, cfg['seed'], epoch)[0]
            with worker_feed(dataset, model.superpixel_method, microbatches([indices], cfg['batch_size']), workers):
                stats = t1.train_group(model, optimizer, dataset, indices, train_weights, cfg, device, progress, audit=True)
            after = t1.cpu_tree(model.state_dict()); deltas = {}
            for prefix in ('regional.backbone.', 'regional.projection.', 'preparer.', 'encoder.', 'classifier.', 'graph_stage.'):
                names = [n for n, _ in model.named_parameters() if n.startswith(prefix)]
                if not names: continue
                deltas[prefix] = sum(float((after[n] - before[n]).abs().sum()) for n in names)
                require(deltas[prefix] > 0, f'{variant}: {prefix} parameters did not update.')
            expected_microbatches = math.ceil(4 / cfg['batch_size'])
            bn_names = [n for n in before if n.endswith('num_batches_tracked')]
            require(bool(bn_names) and all(int(after[n] - before[n]) == expected_microbatches for n in bn_names),
                    'CNN BatchNorm counters did not update for each microbatch.')
            require(all(bool(torch.isfinite(v).all()) for v in after.values() if v.is_floating_point()),
                    'Nonfinite model state after update.')
            require(all(int(s['step']) == epoch + 1 for s in optimizer.state.values()), 'AdamW step state incorrect.')
            lr_used = [g['lr'] for g in optimizer.param_groups]
            # Schedule step with a stand-in loss: the smoke never reads validation images.
            step_after_training(scheduler, cfg)
            step_after_validation(scheduler, stats['loss'], cfg)
            for g in optimizer.param_groups:
                base = cfg['backbone_lr'] if g['name'].startswith('backbone') else cfg['new_lr']
                expected = (base * (1 + math.cos(math.pi * (epoch + 1) / cfg['epochs'])) / 2
                            if cfg['scheduler_name'] == 'cosine' else base)  # plateau: no cut within patience
                require(math.isclose(g['lr'], expected, rel_tol=1e-10, abs_tol=1e-15), 'LR after schedule step differs from reference.')
            probe = stats.pop('last_batch')
            model.eval()
            with torch.no_grad():
                reference = model(probe['cnn'], probe['maps'], segmentation_method=model.superpixel_method)['logits'].cpu()
            probabilities = torch.softmax(reference.double(), -1)
            require(tuple(probabilities.shape) == (len(probe['ids']), 5) and
                    torch.allclose(probabilities.sum(-1), torch.ones(len(probe['ids']), dtype=torch.float64), atol=1e-12) and
                    torch.equal(probabilities.argmax(-1), reference.argmax(-1)),
                    'Probability output check failed.')
            payload = checkpoint_payload(model, optimizer, scheduler, signature, 'smoke', epoch + 1, epoch + 1, {}, cfg)
            t1.atomic_checkpoint(checkpoint, payload)
            steps.append({**stats, 'epoch_index': epoch, 'optimizer_step': epoch + 1,
                          'parameter_l1_changes': deltas, 'BN_batches_added': expected_microbatches, 'lr_used': lr_used,
                          'lr_next_epoch': [g['lr'] for g in optimizer.param_groups]})
            if epoch == 0:
                # Continue the SECOND update from a fresh model/optimizer/scheduler loaded from disk.
                del model, optimizer, scheduler, before, after
                model = classifier.RegionalDRModel(variant, pretrained=False, seed=cfg['seed']).to(device)
                optimizer, scheduler = make_optimizer(model, cfg)
                loaded = load_checkpoint(checkpoint, model, optimizer, scheduler, signature, 'smoke', cfg)
                t1.assert_tree_equal(model.state_dict(), payload['model'])
                t1.assert_tree_equal(optimizer.state_dict(), payload['optimizer'])
                t1.assert_tree_equal(scheduler.state_dict(), payload['scheduler'])
                t1.assert_tree_equal(t1.rng_state(), payload['rng'])
                model.eval()
                with torch.no_grad():
                    replay = model(probe['cnn'], probe['maps'], segmentation_method=model.superpixel_method)['logits'].cpu()
                torch.testing.assert_close(replay, reference, atol=5e-5, rtol=5e-5)
                t1.restore_rng(loaded['rng'])
                del loaded, replay
            print(f'{variant} | {cfg["scheduler_name"]} | optimizer step={epoch + 1}/2 | all active modules updated=PASS | '
                  f'BN train=PASS | loss={stats["loss"]:.5f} (diagnostic)', flush=True)
            del probe, reference, payload
        results[variant] = {'train_image_ids': ids, 'optimizer_steps': 2, 'steps': steps,
                            'boundary_weight': BOUNDARY_WEIGHT[classifier.ABLATIONS[variant][0]],
                            'trainable_parameters': sum(p.numel() for p in model.parameters()),
                            'checkpoint_file': checkpoint.name, 'checkpoint_sha256': d.sha256(checkpoint),
                            'checkpoint_restored_before_second_step': True}
        del model, optimizer, scheduler, dataset, before, after
    t1.verify_readonly(project, provenance, ids)
    checks.update(all_four_variants_actual_updates=True, all_active_modules_updated=True,
                  BN_train_and_running_counters=True, AdamW_groups_and_step_state=True,
                  schedule_step_reference=True, probabilities_sum_to_one=True,
                  model_optimizer_scheduler_RNG_checkpoint_roundtrip=True,
                  resumed_second_update=True, input_files_unchanged=True)
    summary = {'status': 'TECHNICAL_PASS_AWAITING_USER_SUMMARY_REVIEW', 'version': VERSION, 'mode': 'smoke',
               'scheduler_name': cfg['scheduler_name'], 'core_fingerprint': provenance['core_fingerprint'],
               'checks': checks, 'results': results, 'map_workers': workers,
               'unique_train_images': worker.get('worker_check_images', len(ids)), 'validation_images_read': 0,
               'synthetic_training_images': provenance.get('synthetic_training_images'),
               'test_images_read': 0, 'optimizer_steps_total': 8, 'formal_training_started': False,
               'CUDA_peak_allocated_mib': torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else None,
               'elapsed_seconds': time.perf_counter() - STARTED,
               'limitation': 'Two real parameter updates per variant on four train images; not accuracy evidence. '
                             'The schedule step in smoke uses the training loss as a stand-in; validation/test images remain unread.'}
    d.write_json(output / 'smoke_summary_v2.json', summary)
    return summary


# ---------------------------------------------------------------- formal training
def fit(project, weights, train_weights, provenance, cfg, variant, device, output, progress, workers, synthetic, resume=None):
    t1.seed_runtime(cfg['seed'])
    signature = fingerprint({'core': provenance['core_fingerprint'], 'variant': variant})
    model = classifier.RegionalDRModel(variant, pretrained=resume is None, seed=cfg['seed']).to(device)
    optimizer, scheduler = make_optimizer(model, cfg)
    state = new_state(); start_epoch = global_step = 0
    if resume is not None:
        loaded = load_checkpoint(resume, model, optimizer, scheduler, signature, 'train', cfg)
        start_epoch = loaded['epoch_completed']; global_step = loaded['global_step']; state = loaded['selection_state']
        for key, value in new_state().items():
            state.setdefault(key, value)
        require(0 < start_epoch < cfg['epochs'], 'Checkpoint already reached the requested epoch limit.')
        require(state['bad_epochs'] < cfg['patience'], 'Checkpoint already triggered early stopping.')
        best_name = state['best_checkpoint_file']
        require(isinstance(best_name, str) and Path(best_name).name == best_name and
                (output / best_name).is_file() and d.sha256(output / best_name) == state['best_checkpoint_sha256'],
                'Best checkpoint missing/changed in resumed run.')
        low_name = state['lowest_loss_checkpoint_file']
        require(isinstance(low_name, str) and Path(low_name).name == low_name and
                (output / low_name).is_file() and d.sha256(output / low_name) == state['lowest_loss_checkpoint_sha256'],
                'Lowest-loss checkpoint missing/changed in resumed run.')
    train = TrainingImages(project, synthetic, cfg['seed'], verify_file_hash=True)   # without synthetic: the v1 training split
    val = d.AptosDataset(project, 'validation', seed=cfg['seed'], verify_file_hash=True)
    progress.updates = global_step; stop = False
    for epoch in range(start_epoch, cfg['epochs']):
        train.set_epoch(epoch); model.train()
        progress.reset(f'TRAIN {variant} {cfg["scheduler_name"]} epoch {epoch + 1}/{cfg["epochs"]}', len(train))
        numerator = denominator = 0.; started = time.perf_counter(); lrs = [g['lr'] for g in optimizer.param_groups]
        groups = t1.index_groups(len(train), 4, cfg['seed'], epoch)
        with worker_feed(train, model.superpixel_method, microbatches(groups, cfg['batch_size']), workers):
            for indices in groups:
                step = t1.train_group(model, optimizer, train, indices, train_weights, cfg, device, progress)
                numerator += step['numerator']; denominator += step['denominator']; global_step += 1
                del step
        step_after_training(scheduler, cfg)
        progress.reset(f'VALIDATION {variant} epoch {epoch + 1}/{cfg["epochs"]}', len(val))
        with worker_feed(val, model.superpixel_method, validation_batches(len(val), cfg['batch_size']), workers):
            metrics, predictions = evaluate(model, val, weights, cfg['batch_size'], device, progress)   # real-only weights
        require(metrics['qwk'] is not None and math.isfinite(metrics['qwk']), 'Undefined/nonfinite validation QWK.')
        best_update, stop = update_selection(state, metrics, epoch + 1, cfg)
        step_after_validation(scheduler, metrics['weighted_loss'], cfg)
        lr_next = [g['lr'] for g in optimizer.param_groups]
        if cfg['scheduler_name'] == 'plateau' and any(n < u for n, u in zip(lr_next, lrs)):
            state['lr_reductions'] += 1
        if device.type == 'cuda':
            for key, value in (('cuda_peak_allocated_mib', torch.cuda.max_memory_allocated(device)),
                               ('cuda_peak_reserved_mib', torch.cuda.max_memory_reserved(device))):
                state[key] = max(value / 2**20, state[key] or 0.)
        row = {'epoch': epoch + 1, 'optimizer_steps': global_step, 'train_weighted_loss': numerator / denominator,
               'validation': metrics, 'lr_used': lrs, 'lr_next': lr_next,
               'elapsed_seconds': time.perf_counter() - started, 'map_workers': workers, 'bad_epochs': state['bad_epochs'],
               'best_val_loss_so_far': state['best_val_loss'], 'best_qwk_epoch_so_far': state['best_epoch'],
               'cuda_peak_allocated_mib_so_far': state['cuda_peak_allocated_mib'],
               'cuda_peak_reserved_mib_so_far': state['cuda_peak_reserved_mib']}
        state['history'].append(row)
        previous_best = state['best_checkpoint_file']
        if best_update:
            state['best_checkpoint_file'] = f'best_epoch_{epoch + 1:04d}.pt'; state['best_checkpoint_sha256'] = None
            t1.atomic_checkpoint(output / state['best_checkpoint_file'],
                                 checkpoint_payload(model, optimizer, scheduler, signature, 'train', epoch + 1, global_step, state, cfg))
            state['best_checkpoint_sha256'] = d.sha256(output / state['best_checkpoint_file'])
        previous_lowest = state['lowest_loss_checkpoint_file']
        if state['best_loss_epoch'] == epoch + 1:
            state['lowest_loss_checkpoint_file'] = f'lowest_loss_epoch_{epoch + 1:04d}.pt'; state['lowest_loss_checkpoint_sha256'] = None
            t1.atomic_checkpoint(output / state['lowest_loss_checkpoint_file'],
                                 checkpoint_payload(model, optimizer, scheduler, signature, 'train', epoch + 1, global_step, state, cfg))
            state['lowest_loss_checkpoint_sha256'] = d.sha256(output / state['lowest_loss_checkpoint_file'])
        np.savez_compressed(output / f'validation_epoch_{epoch + 1:04d}.npz', **predictions)
        t1.atomic_checkpoint(output / 'last.pt', checkpoint_payload(model, optimizer, scheduler, signature, 'train', epoch + 1, global_step, state, cfg))
        d.write_json(output / 'training_history_v2.json', state['history'])
        if best_update and previous_best and previous_best != state['best_checkpoint_file']:
            old_best = output / previous_best
            if old_best.is_file(): old_best.unlink()
        if previous_lowest and previous_lowest != state['lowest_loss_checkpoint_file']:
            old_lowest = output / previous_lowest
            if old_lowest.is_file(): old_lowest.unlink()
        print(f'Epoch {epoch + 1}/{cfg["epochs"]} | train CE={row["train_weighted_loss"]:.5f} | '
              f'val CE={metrics["weighted_loss"]:.5f} (best {state["best_val_loss"]:.5f}, bad {state["bad_epochs"]}/{cfg["patience"]}) | '
              f'val QWK={metrics["qwk"]:.5f} | macro-F1={metrics["macro_f1"]:.5f} | best QWK epoch={state["best_epoch"]} | '
              f'next LR new layers={lr_next[-1]:.2e}', flush=True)
        if stop: break
    t1.verify_readonly(project, provenance, [])
    record = provenance.get('synthetic_training_images')
    if record is not None:
        require(d.sha256(project['root'] / record['manifest']) == record['manifest_sha256'], 'The synthetic manifest changed during the run.')
    summary = {'status': 'TRAINING_COMPLETE', 'version': VERSION, 'mode': 'train', 'variant': variant,
               'boundary_weight': BOUNDARY_WEIGHT[model.superpixel_method],
               'scheduler_name': cfg['scheduler_name'], 'epochs_completed': len(state['history']),
               'optimizer_steps': global_step, 'best_epoch': state['best_epoch'],
               'best_validation_metrics': state['best'], 'best_loss_epoch': state['best_loss_epoch'],
               'best_validation_loss': state['best_val_loss'], 'stopped_early': stop,
               'lr_reductions': state['lr_reductions'], 'train_images': len(train), 'validation_images': len(val),
               'synthetic_images': len(synthetic), 'synthetic_training_images': record,
               'test_images_read': 0, 'best_checkpoint': state['best_checkpoint_file'], 'last_checkpoint': 'last.pt',
               'lowest_loss_checkpoint': state['lowest_loss_checkpoint_file'],
               'CUDA_peak_allocated_mib': state['cuda_peak_allocated_mib'],
               'CUDA_peak_reserved_mib': state['cuda_peak_reserved_mib'],
               'map_workers_this_process': workers, 'elapsed_seconds_this_process': time.perf_counter() - STARTED,
               'limitation': 'Validation selects the checkpoint and stops training; test and external evaluation remain separate.'}
    d.write_json(output / 'training_summary_v2.json', summary)
    return summary


# ---------------------------------------------------------------- command line
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=PROJECT_ROOT, help='project root (default: folder above v2/)')
    parser.add_argument('--mode', choices=['smoke', 'train'], default='smoke')
    parser.add_argument('--scheduler', choices=SCHEDULERS, required=True)
    parser.add_argument('--variant', choices=list(classifier.ABLATIONS))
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
    parser.add_argument('--synthetic-manifest', type=Path,
                        help='Exp 2: CSV manifest of synthetic training images inside environment/synthesis_v2 (columns '
                             'id_code, diagnosis, split, source, output_path, output_sha256); added to TRAIN only. '
                             'A resumed run uses the manifest stored in its configuration.')
    args = parser.parse_args(); output = None
    try:
        require(args.device != 'cuda' or torch.cuda.is_available(), 'CUDA unavailable.')
        device = torch.device('cuda' if args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available()) else 'cpu')
        require(args.epochs >= 2 and args.patience > 0 and 0 <= args.seed < 2**32, 'Invalid epoch/patience/seed setting.')
        require(all(math.isfinite(v) for v in (args.backbone_lr, args.new_lr, args.weight_decay)) and
                0 < args.backbone_lr < args.new_lr and args.weight_decay >= 0, 'Need 0 < backbone LR < new LR and decay >= 0.')
        require((args.mode == 'smoke' and args.variant is None and args.resume is None) or
                (args.mode == 'train' and args.variant is not None), 'Smoke checks all variants; train requires --variant.')
        workers = default_workers() if args.map_workers is None else args.map_workers
        require(0 <= workers <= 64, 'Invalid --map-workers (0-64).')
        cfg = {**SETTINGS, 'batch_size': args.batch_size, 'accumulation_steps': 4 // args.batch_size,
               'epochs': args.epochs, 'patience': args.patience, 'backbone_lr': args.backbone_lr,
               'new_lr': args.new_lr, 'weight_decay': args.weight_decay, 'seed': args.seed,
               'scheduler_name': args.scheduler}
        torch.set_num_threads(min(4, torch.get_num_threads())); t1.seed_runtime(cfg['seed'])
        print(f'Image preparation: {workers} worker process{"es" if workers > 1 else ""}' if workers else
              'Image preparation: in the training process (no worker processes)', flush=True)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        root = args.root.resolve()
        manifest = resume_manifest(root, args.resume if args.mode == 'train' else None, args.synthetic_manifest)
        project, weights, ids, provenance = load_context(root, args.classifier_run, cfg, device)
        train_weights, synthetic = add_synthetic(root, manifest, project, weights, provenance, device)
        if synthetic:
            record = provenance['synthetic_training_images']
            print(f"Synthetic training images: {record['images']} from {record['manifest']} | per grade {record['counts_by_grade']} | "
                  f"training weights {[round(w, 3) for w in record['train_class_weights']]} | "
                  f"monitor weights (real only) {[round(w, 3) for w in record['monitor_class_weights']]}", flush=True)
        resume = None
        if args.mode == 'train':
            smoke_source = find_smoke_run(root, args.smoke_run, provenance['core_fingerprint'], workers)
            provenance['upstream_smoke_run'] = str(smoke_source)
            if args.resume is not None:
                resume = (args.resume if args.resume.is_absolute() else root / args.resume).resolve()
                require(resume.is_file() and resume.name == 'last.pt', 'Resume requires an existing last.pt (not best/smoke).')
                require(resume.parent.parent == (root / 'environment/data_audit' / VERSION).resolve(),
                        'Resume checkpoint must belong to this project training_v2 run directory.')
                output = resume.parent
                existing = json.loads((output / 'training_config_v2.json').read_text(encoding='utf-8'))
                require(existing['mode'] == 'train' and existing['variant'] == args.variant and
                        existing['scheduler_name'] == args.scheduler and
                        existing['core_fingerprint'] == provenance['core_fingerprint'], 'Resume run configuration differs.')
        if output is None:
            output = root / 'environment/data_audit' / VERSION / ('run_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:6])
            output.mkdir(parents=True, exist_ok=False)
            d.write_json(output / 'training_config_v2.json', {'version': VERSION, 'mode': args.mode, 'variant': args.variant,
                                                               'scheduler_name': args.scheduler, 'settings': cfg,
                                                               'map_workers_first_process': workers, **provenance})
        with t1.Progress() as progress:
            if args.mode == 'smoke':
                summary = smoke_check(project, weights, train_weights, ids, provenance, cfg, device, output, progress, workers, synthetic)
            else:
                summary = fit(project, weights, train_weights, provenance, cfg, args.variant, device, output, progress, workers,
                              synthetic, resume)
        if args.mode == 'smoke':
            print(f'\nV2 SMOKE CHECK: PASS | scheduler={args.scheduler} (technical checks only; formal training not started)')
            print('Plateau schedule vs reference: PASS | Cosine T_max=epochs: PASS | Early stop on validation loss: PASS | '
                  'Checkpoint on QWK: PASS')
            print('Weighted accumulation: PASS | All active module updates: PASS | CNN BN train: PASS | Probabilities: PASS')
            print(f"Boundary weight: A1/A3 = {BOUNDARY_WEIGHT['boundary_slic']:g} (v1: 2), A0/A2 = 0 | "
                  f"superpixels match: PASS | differ from v1 maps: {summary['checks']['boundary_slic_maps_differ_from_v1_weight']}")
            if workers:
                print(f"Worker processes: {workers} | worker output = serial output, bit for bit: PASS "
                      f"({summary['checks']['worker_check_items']} items, {summary['checks']['worker_check_images']} TRAIN images)")
            else:
                print('Worker processes: 0 (images prepared in the training process; worker check not run)')
            if synthetic:
                c = summary['checks']
                print(f"Synthetic training images: {c['synthetic_images']} (per grade {c['synthetic_counts_by_grade']}) | "
                      f"labels, hashes and augmentation: PASS ({c['synthetic_check_items']} items) | worker output = serial output: "
                      f"{'PASS' if workers else 'not checked (no worker processes)'} | class weights: PASS")
            print('Model/optimizer/scheduler/RNG checkpoint restore: PASS | Validation/test images read: 0')
            if device.type == 'cuda':
                print(f'CUDA peak allocated: {summary["CUDA_peak_allocated_mib"]:.1f} MiB')
        else:
            print(f'\nTRAINING COMPLETE | {args.variant} | {args.scheduler} | epochs {summary["epochs_completed"]} | '
                  f'best QWK epoch {summary["best_epoch"]} | stopped early: {summary["stopped_early"]} | '
                  f'synthetic training images: {summary["synthetic_images"]} | test images read: 0')
        print(f'Total elapsed: {time.perf_counter() - STARTED:.1f}s\nSaved: {output}')
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        message = f'{type(exc).__name__}: {exc}'
        print(f'\nTRAINING RUN STOPPED | {message}', flush=True)
        if output is not None:
            d.write_json(output / ('interruption_' + uuid4().hex[:6] + '.json'), {'status': 'STOPPED', 'error': message,
                         'note': 'Existing atomic epoch checkpoints remain intact. No silent setting fallback.'})
        if isinstance(exc, torch.OutOfMemoryError):
            print('CUDA memory was insufficient. The script did not change the experiment settings.')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
