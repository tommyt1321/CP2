r"""CP2 v2 timing: how long one training epoch takes on this machine. No training run is created.

Run from the project root, after the v2 smoke has passed on the same machine type:

    python v2/time_v2.py                  # A3: 3 warm-up + 30 timed optimizer updates, 50 timed eval batches
    python v2/time_v2.py --variant A2

What it does:
  * builds the model exactly as train_v2.py does (same settings, seed, 4 CPU threads, cuDNN
    settings, data and code checks through train_v2.load_context);
  * prepares the images with the same worker processes as train_v2.py (--map-workers, default
    CPUs - 1, at most 8; 0 = in this process);
  * times real optimizer updates (train_v1.train_group: batch 2 x accumulation 2) on TRAIN
    images of epoch 0, in the training order;
  * times eval-mode forward passes on TRAIN images with the validation preprocessing
    (no augmentation), as a stand-in for the validation pass, so no validation image is read;
  * extrapolates: epoch = mean update time x updates per epoch + eval time per image x
    validation images; r = this epoch / laptop epoch (median epoch time of the v1 runs on the
    RTX 3050 laptop, per variant);
  * samples GPU utilisation with nvidia-smi during the timed updates.
The throwaway model is never saved. Output: one JSON under
environment/data_audit/training_v2/timing/. Validation and test images read: 0.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
for path in (PROJECT_ROOT, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import argparse
from datetime import datetime, timezone
import math
import os
import platform
import subprocess
import threading
import time

import numpy as np
import torch
from torch.nn import functional as F
import train_v2 as t2

t1, d, classifier, require = t2.t1, t2.d, t2.classifier, t2.require
try:
    import resource  # Linux / macOS only
except ImportError:  # pragma: no cover - Windows
    resource = None

LAPTOP_EPOCH_H = {'A0': 0.557, 'A1': 0.558, 'A2': 0.473, 'A3': 0.763}  # RTX 3050 Laptop, v1 runs (median)


class GpuSampler:
    """Reads nvidia-smi every 0.5 s in the background (utilisation %, memory used MiB)."""
    def __init__(self):
        self.samples, self.proc, self.thread = [], None, None

    def start(self):
        try:
            self.proc = subprocess.Popen(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used',
                                          '--format=csv,noheader,nounits', '-lms', '500'],
                                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except (FileNotFoundError, OSError):
            self.proc = None
            return self
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()
        return self

    def _read(self):
        for line in self.proc.stdout:
            parts = [p.strip() for p in line.split(',')]
            try:
                self.samples.append((float(parts[0]), float(parts[1])))
            except (ValueError, IndexError):
                pass

    def stop(self):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            if self.thread is not None:
                self.thread.join(timeout=5)
        return self.samples


def describe(samples):
    if not samples:
        return {'samples': 0}
    util = np.array([s[0] for s in samples]); mem = np.array([s[1] for s in samples])
    return {'samples': int(len(samples)), 'utilisation_mean_pct': float(util.mean()),
            'utilisation_median_pct': float(np.median(util)), 'memory_used_max_mib': float(mem.max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=PROJECT_ROOT, help='project root (default: folder above v2/)')
    parser.add_argument('--variant', choices=list(classifier.ABLATIONS), default='A3')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--classifier-run', type=Path)
    parser.add_argument('--warmup', type=int, default=3, help='untimed optimizer updates first')
    parser.add_argument('--updates', type=int, default=30, help='timed optimizer updates (4 images each)')
    parser.add_argument('--eval-batches', type=int, default=50, help='timed eval batches (2 images each)')
    parser.add_argument('--map-workers', type=int, default=None,
                        help='worker processes for the image preparation (default: CPUs - 1, at most 8; 0 = none)')
    args = parser.parse_args()
    started = time.perf_counter()
    try:
        require(args.warmup >= 0 and args.updates >= 1 and args.eval_batches >= 1, 'Invalid timing counts.')
        workers = t2.default_workers() if args.map_workers is None else args.map_workers
        require(0 <= workers <= 64, 'Invalid --map-workers (0-64).')
        require(args.device != 'cuda' or torch.cuda.is_available(), 'CUDA unavailable.')
        device = torch.device('cuda' if args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available()) else 'cpu')
        # Same settings as train_v2.main with its defaults; the schedule does not change the step cost.
        cfg = {**t2.SETTINGS, 'batch_size': 2, 'accumulation_steps': 2, 'epochs': 100, 'patience': 15,
               'backbone_lr': 1e-5, 'new_lr': 1e-4, 'weight_decay': 1e-4, 'seed': 42, 'scheduler_name': 'cosine'}
        torch.set_num_threads(min(4, torch.get_num_threads())); t1.seed_runtime(cfg['seed'])
        root = args.root.resolve()
        project, weights, _, provenance = t2.load_context(root, args.classifier_run, cfg, device)
        model = classifier.RegionalDRModel(args.variant, pretrained=True, seed=cfg['seed']).to(device)
        optimizer, _ = t2.make_optimizer(model, cfg)
        train = d.AptosDataset(project, 'train', seed=cfg['seed'], verify_file_hash=True)
        train.set_epoch(0)
        groups = t1.index_groups(len(train), 4, cfg['seed'], 0)
        n_validation = len(project['rows']['validation'])  # metadata row count; no image is read

        def sync():
            if device.type == 'cuda':
                torch.cuda.synchronize(device)

        order = [groups[i % len(groups)] for i in range(args.warmup + args.updates)]
        print(f'Timing {args.variant} on {device.type} | warm-up {args.warmup} | timed updates {args.updates} | '
              f'eval batches {args.eval_batches} | worker processes {workers}', flush=True)
        model.train()
        # One worker pass covers the warm-up and the timed updates, as in a training epoch.
        with t2.worker_feed(train, model.superpixel_method, t2.microbatches(order, cfg['batch_size']), workers):
            for indices in order[:args.warmup]:
                t1.train_group(model, optimizer, train, indices, weights, cfg, device)
            sync()
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            sampler = GpuSampler().start()
            update_seconds = []
            for k, indices in enumerate(order[args.warmup:], 1):
                sync(); t0 = time.perf_counter()
                t1.train_group(model, optimizer, train, indices, weights, cfg, device)
                sync(); update_seconds.append(time.perf_counter() - t0)
                if k % 10 == 0 or k == args.updates:
                    print(f'  update {k}/{args.updates}: mean {np.mean(update_seconds):.2f} s', flush=True)
            gpu_train = describe(sampler.stop())

        # Validation stand-in: TRAIN images through the validation preprocessing (no augmentation).
        eval_set = d.AptosDataset(project, 'train', seed=cfg['seed'], verify_file_hash=True)
        eval_set.augment = None
        pairs = [list(range(i, min(i + 2, len(eval_set)))) for i in range(0, len(eval_set), 2)]
        eval_order = [pairs[b % len(pairs)] for b in range(args.eval_batches)]
        model.eval(); eval_seconds = []; eval_images = 0
        sampler = GpuSampler().start()
        with torch.no_grad(), t2.worker_feed(eval_set, model.superpixel_method, eval_order, workers):
            for indices in eval_order:
                sync(); t0 = time.perf_counter()
                batch = t1.prepare_microbatch(eval_set, indices, model.superpixel_method, device)
                logits = model(batch['cnn'], batch['maps'], segmentation_method=model.superpixel_method)['logits']
                loss = F.cross_entropy(logits, batch['labels'], weight=weights, reduction='sum')
                require(bool(torch.isfinite(loss)), 'Nonfinite eval loss.')
                logits.argmax(-1).cpu()
                sync(); eval_seconds.append(time.perf_counter() - t0); eval_images += len(indices)
        gpu_eval = describe(sampler.stop())

        updates_per_epoch = len(groups)
        train_h = float(np.mean(update_seconds)) * updates_per_epoch / 3600
        validation_h = sum(eval_seconds) / eval_images * n_validation / 3600
        epoch_h = train_h + validation_h
        laptop_h = LAPTOP_EPOCH_H[args.variant]
        summary = {
            'version': 'timing_v2', 'variant': args.variant, 'created_utc': datetime.now(timezone.utc).isoformat(),
            'node': platform.node(), 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
            'slurm_partition': os.environ.get('SLURM_JOB_PARTITION'),
            'device': device.type, 'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
            'cpu_count': os.cpu_count(),
            'cpus_allowed': len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
            'torch_threads': torch.get_num_threads(), 'map_workers': workers, 'versions': provenance['core']['versions'],
            'core_fingerprint': provenance['core_fingerprint'],
            'warmup_updates': args.warmup, 'timed_updates': args.updates,
            'update_seconds': update_seconds, 'update_seconds_mean': float(np.mean(update_seconds)),
            'update_seconds_median': float(np.median(update_seconds)),
            'updates_per_epoch': updates_per_epoch, 'train_images': len(train),
            'eval_batches': args.eval_batches, 'eval_images': eval_images,
            'eval_seconds_per_image': sum(eval_seconds) / eval_images, 'validation_images': n_validation,
            'estimate_train_hours_per_epoch': train_h, 'estimate_validation_hours_per_epoch': validation_h,
            'estimate_epoch_hours': epoch_h, 'laptop_epoch_hours': laptop_h, 'r_vs_laptop': epoch_h / laptop_h,
            'estimate_hours_100_epochs': 100 * epoch_h, 'estimate_hours_40_epochs': 40 * epoch_h,
            'full_epochs_per_24h': math.floor(24 / epoch_h) if epoch_h > 0 else None,
            'gpu_during_updates': gpu_train, 'gpu_during_eval': gpu_eval,
            'cuda_peak_allocated_mib': torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else None,
            'cpu_peak_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else None,
            'validation_images_read': 0, 'test_images_read': 0, 'model_saved': False,
            'elapsed_seconds': time.perf_counter() - started,
            'method': 'mean timed update x updates per epoch + eval seconds per image x validation images; '
                      'eval uses TRAIN images with the validation preprocessing; laptop reference = median v1 epoch',
        }
        out_dir = root / 'environment/data_audit' / t2.VERSION / 'timing'
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = (summary['slurm_partition'] or platform.node() or 'local').replace('/', '_')
        out = out_dir / f"timing_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{args.variant}_{tag}.json"
        d.write_json(out, summary)

        util = gpu_train.get('utilisation_mean_pct')
        print(f"\nV2 TIMING | {args.variant} | partition {summary['slurm_partition'] or '-'} | {summary['gpu'] or device.type} | "
              f"CPUs {summary['cpus_allowed']} (torch threads {summary['torch_threads']}) | worker processes {workers}")
        print(f"Training: {args.updates} timed updates, mean {summary['update_seconds_mean']:.2f} s "
              f"(median {summary['update_seconds_median']:.2f} s) x {updates_per_epoch} updates = {train_h:.3f} h per epoch")
        print(f"Validation estimate: {summary['eval_seconds_per_image']:.3f} s per image x {n_validation} images = {validation_h:.3f} h")
        print(f"Epoch estimate: {epoch_h:.3f} h | laptop {laptop_h:.3f} h | r = {epoch_h / laptop_h:.2f}")
        print(f"100 epochs: {100 * epoch_h:.1f} h | 40 epochs: {40 * epoch_h:.1f} h | full epochs per 24 h: {summary['full_epochs_per_24h']}")
        print('GPU utilisation during updates: ' + (f'mean {util:.0f}% (median {gpu_train["utilisation_median_pct"]:.0f}%), '
              f'memory used max {gpu_train["memory_used_max_mib"]:.0f} MiB' if util is not None else 'not available'))
        if summary['cuda_peak_allocated_mib'] is not None:
            print(f"CUDA peak allocated: {summary['cuda_peak_allocated_mib']:.0f} MiB")
        if summary['cpu_peak_rss_mib'] is not None:
            print(f"CPU memory peak (this process): {summary['cpu_peak_rss_mib']:.0f} MiB")
        print(f'Validation/test images read: 0 | model saved: no | elapsed {summary["elapsed_seconds"]:.0f} s\nSaved: {out}')
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        print(f'\nTIMING STOPPED | {type(exc).__name__}: {exc}', flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
