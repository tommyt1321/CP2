r"""List the v2 runs and their state (read-only; safe on the login node).

    ~/envs/cp2/bin/python ~/CP2/v2/status_v2.py

For each training run: variant, scheduler, synthetic training images (Exp 2) or copied rows (Exp 3), epochs saved, the last
epoch's validation loss and QWK, the early-stopping counter, when the last epoch was saved, and whether
the run has finished. For a run that is not finished and whose job is no longer in `squeue`, it prints
the command that continues it. Smoke runs are listed in one line each.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / 'environment' / 'data_audit' / 'training_v2'


def load(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def ago(path):
    minutes = (time.time() - path.stat().st_mtime) / 60
    return f'{minutes:.0f} min ago' if minutes < 120 else f'{minutes / 60:.1f} h ago'


def synthetic(cfg):
    record = cfg.get('synthetic_training_images')
    copies = cfg.get('oversampled_training_images')
    if copies:
        return f" | Exp 3 oversampling: {copies.get('copies')} copied rows"
    return f" | synthetic images {record.get('images')} ({record.get('manifest')})" if record else ''


def main():
    runs = sorted(p for p in FOLDER.glob('run_*') if p.is_dir()) if FOLDER.is_dir() else []
    if not runs:
        print(f'No v2 runs under {FOLDER}')
        return 0
    smokes = []
    for run in runs:
        cfg = load(run / 'training_config_v2.json') or {}
        if cfg.get('mode') == 'smoke':
            summary = load(run / 'smoke_summary_v2.json') or {}
            ok = str(summary.get('status', '')).startswith('TECHNICAL_PASS')
            smokes.append(f"  {run.name} | {cfg.get('scheduler_name')} | {'PASS' if ok else 'not passed'} | "
                          f"{cfg.get('gpu') or 'cpu'}{synthetic(cfg)}")
            continue
        if cfg.get('mode') != 'train':
            continue
        history = load(run / 'training_history_v2.json') or []
        summary = load(run / 'training_summary_v2.json')
        print(f"{run.name} | {cfg.get('variant')} | {cfg.get('scheduler_name')} | {cfg.get('gpu') or 'cpu'}{synthetic(cfg)}")
        if history:
            last = history[-1]
            val = last['validation']
            print(f"  epochs saved: {len(history)} (last saved {ago(run / 'training_history_v2.json')}) | "
                  f"val loss {val['weighted_loss']:.4f} (best {last['best_val_loss_so_far']:.4f}) | QWK {val['qwk']:.4f} | "
                  f"no improvement for {last['bad_epochs']}/{cfg.get('settings', {}).get('patience', 10)} epochs | "
                  f"best-QWK epoch so far {last['best_qwk_epoch_so_far']}")
        else:
            print('  no epoch finished yet')
        if summary is not None:
            print(f"  FINISHED | epochs {summary.get('epochs_completed')} | best QWK epoch {summary.get('best_epoch')} | "
                  f"stopped early: {summary.get('stopped_early')}")
        elif (run / 'last.pt').is_file():
            rel = (run / 'last.pt').relative_to(ROOT).as_posix()
            print('  not finished. If its job is still in `squeue -u $USER`, it is running; otherwise continue it with:')
            if cfg.get('oversampled_training_images'):
                print(f"  sbatch --job-name=a3-exp3 --partition=gpu-4c-l4-1g,gpu-8c-l4-1g "
                      f"~/CP2/v2/hpc/oversample.sbatch train {rel}")
            else:
                name = 'exp2' if cfg.get('synthetic_training_images') else cfg.get('scheduler_name')
                print(f"  sbatch --job-name={cfg.get('variant', '').lower()}-{name} "
                      f"~/CP2/v2/hpc/train.sbatch {cfg.get('variant')} {cfg.get('scheduler_name')} {rel}")
        for stop in sorted(run.glob('interruption_*.json')):
            note = load(stop) or {}
            print(f"  stopped with an error once: {note.get('error')}")
    if smokes:
        print('Smoke runs:')
        print('\n'.join(smokes))
    return 0


if __name__ == '__main__':
    sys.exit(main())
