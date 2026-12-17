r"""CP2 v2: the v1 explanation (XAI) pipeline for the two v2 A3 models, Exp1_A3 and Exp2a_A3.

In ~/CP2 (on SACF through v2/hpc/xai.sbatch and v2/hpc/xai_boundary.sbatch):
    python v2/xai_v2.py Exp1_A3                 # stages 1-5 for this model; the same command continues after a stop
    python v2/xai_v2.py Exp2a_A3
    python v2/xai_v2.py boundary                # stage 6 (no model, CPU)
    python v2/xai_v2.py Exp1_A3 --check-only    # inputs only: run records, checkpoint, v2 evaluation, code

Each stage is the v1 A3 stage with the same images, settings and v1 functions (the v1 files are imported, never edited):
 1  Attention Rollout preview  5 fixed training images (first ID of each grade)                       attention_rollout_v1
 2  GAT relation preview       the same 5 images and superpixel maps                                  gat_relations_v1
 3  Faithfulness diagnostic    the same 5 images: ranked vs random regions and GAT pairs              faithfulness_v1
 4  Test XAI                   all 524 APTOS test images: rollout, GAT relations, interventions       xai_test_v1
 5  IDRiD localisation         81 IDRiD segmentation images: top 1/5/10/20% regions vs lesion masks   idrid_xai_v1
 6  Boundary quality           no model: SLIC (weight 0) vs boundary-aware SLIC (weight 50), 81 images idrid_boundary_quality_v1

What differs from v1, only because the models are the v2 ones:
 * model: the validation-selected v2 checkpoint, checked as in evaluate_v2.py (run records, selection rule replayed,
   strict load). The v1 stages were tied to the v1 evaluation and the v1 epoch-21 checkpoint instead.
 * superpixels: the boundary weight stored in the checkpoint (50 for A3), where the v1 stages hard-code 2.
   explain_sample below is attention_rollout_v1.explain_sample with the weight as an argument; with weight 2 it
   returns exactly the v1 output. Stages 2-4 reuse the maps it made; stage 6 compares weight 0 with 50 (v1: 0 with 2).
 * reference predictions: the accepted v2 evaluation (EVALUATION). Every test image's live logits must match the
   evaluation's (|difference| <= 5e-4 and the same predicted grade), as v1 checked against its evaluation cache.
 * IDRiD: the preprocessing records name the laptop folder C:\CP2\IDRiD\processed_384_v1, so the folder is matched
   by name and every file by its recorded SHA-256, and Pillow is recorded instead of required (as in evaluate_v2.py).
 * outputs: environment/data_audit/xai_v2/<model>/<stage>/ and xai_v2/boundary_quality_K256_w50/; file names inside
   come from the v1 functions (*_v1.npz/.csv/.json). Figure titles name the model where the v1 function takes a name.
Resume: as in v1, results are committed per image (stages 3-4 per intervention). Running the same command again
continues and refuses to mix results made with other code, data, model or settings. At the end each target packs its
summary files (not the per-image evidence) into environment/data_audit/xai_v2/<target>_results.tar for download.
"""
from __future__ import annotations

import sys
from pathlib import Path, PureWindowsPath

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
for _folder in (PROJECT_ROOT, HERE):  # v1 modules live in the project root, v2 modules in v2/
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import math
import shutil
import tarfile
import time

STARTED = time.perf_counter()
if __name__ == '__main__':
    print('Loading explanation libraries...', flush=True)
import numpy as np
import PIL
from PIL import Image
import torch
import evaluate_v2 as e2                 # v2 run and checkpoint checks, model loading (imports train_v2)
import xai_test_v1 as xt                 # imports faithfulness_v1 -> gat_relations_v1 -> attention_rollout_v1
import idrid_boundary_quality_v1 as bq   # imports idrid_xai_v1 -> idrid_evaluate_v1, idrid_preprocess_v1

f, gr, ar, ix = xt.f, xt.gr, xt.ar, bq.ix
tv, ev, ie, d = e2.tv, e2.ev, e2.ie, e2.d
tr, pp, audit = ar.tr, ix.pp, ix.audit
require = ar.require

VERSION = 'xai_v2'
OUTPUT = 'environment/data_audit/xai_v2'
MODELS = ('Exp1_A3', 'Exp2a_A3')         # labels of evaluate_v2.MODELS
BOUNDARY = 'boundary'
BOUNDARY_FOLDER = 'boundary_quality_K256_w50'
STAGES = ('1_rollout_preview', '2_gat_relations_preview', '3_faithfulness_preview', '4_test_xai', '5_idrid_localisation')
# The accepted v2 evaluation of 16 Dec 2026 (job of 16-17 Dec); its test logits are the reference for stage 4.
EVALUATION = 'environment/data_audit/evaluation_v2/run_20261216_155246_9f5707'
EVALUATION_SUMMARY_SHA = '7c8d186f0c891263e52da305a74f420c02fb5dcbd72a9955c3ff93c4ae0d420e'
# The v1 explanation files as accepted and committed (LF line endings).
V1_CODE = {
    'attention_rollout_v1.py': 'abf98a5f174d8e7730f52873f630d80a548549e99c4e3701f9d9e5aa882ae98e',
    'gat_relations_v1.py': 'eb1a3383ad9b18d6022fcdfcab39a0ed4111bfb2e126fd97615d3c23f793bc07',
    'faithfulness_v1.py': 'a735db0def8d7ddd89d7e04b5d8e36bcde53a09674b0498dad961bffc0881ac0',
    'xai_test_v1.py': 'b78c338cf7d4833bc24fc3892313f5cd64053a3bb0fb3e63cd6ea30786a6130e',
    'idrid_xai_v1.py': 'dbe453bfc690ccf8e18b1a5240fc12329e32a5f88d2ada34eae3cab85564b9e4',
    'idrid_boundary_quality_v1.py': '75bbc09e7122a0f29cd6da0fa1eb8f4058244cb3fb22076fe39704be3d7cb5fc',
    'idrid_preprocess_v1.py': '7b249e325e0e6bc3f11b7848f422aac03125ee1878e7ff6bf2dfba137b421a97',
    'idrid_evaluate_v1.py': '68c528c227f52dd185bd771f498e072e181d365866bc7dfa428ff0bcdaa79345',
    'idrid_audit_v1.py': '9c4f086e8efb471275878cd23682f4c78f4f8bfab63e209df6d96aba842af098',
}
TEST_FREE_GB = 4.5   # free space needed before stage 4 starts (its per-image evidence is about 2 GB per model)


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def check_v1_code():
    for module in (ar, gr, f, xt, ix, bq, pp, ie, audit):
        path = Path(module.__file__).resolve()
        require(d.sha256(path) == V1_CODE[path.name],
                f'{path.name} differs from the accepted v1 file (LF line endings); the v1 files must stay unchanged.')


def code_files():
    """Every code file the stages use, with its SHA-256."""
    modules = (*tv.t1.MODULES, tv.t1, tv, e2, ev, ie, audit, pp, pp.aptos, ar, gr, f, xt, ix, bq)
    files = {Path(m.__file__).resolve(): None for m in modules}
    files[Path(__file__).resolve()] = None
    return {path: d.sha256(path) for path in files}


def to_uint8(sample):
    return np.rint(ar.as_numpy(sample['rgb']).transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)


class Progress(ar.Progress):
    """attention_rollout_v1.Progress with one line every 60 s and the fields xai_test_v1.execute_image updates."""

    def __init__(self):
        super().__init__()
        self.job_done = self.job_total = self.saved = 0
        self.target = 'starting'

    def refresh(self):
        while not self.stop.wait(60):
            self.show()

    def show(self):
        n = self.done - self.initial
        eta = ev.clock((time.perf_counter() - self.phase_started) / n * (self.total - self.done)) if n > 0 else '--'
        if self.total and self.done == self.total:
            eta = '00:00:00'
        image = f' | this image {self.job_done}/{self.job_total}' if self.job_total else ''
        print(f'XAI v2 | {self.target} | {self.stage} | {self.done}/{self.total}{image} | '
              f'Elapsed {ev.clock(time.perf_counter() - STARTED)} | Stage ETA {eta}', flush=True)


class Stage:
    """One stage folder: its identity (config), an OS lock and a state file. A folder made with another identity is
    never continued or overwritten; a finished stage is only checked."""
    LOCK = 'evaluation.lock'   # file name used by evaluate_v1.RunLock

    def __init__(self, folder, identity):
        self.folder, self.identity = folder, identity
        self.signature = tr.fingerprint(identity)
        self.config_path = folder / 'stage_config_v2.json'
        self.state_path = folder / 'stage_state_v2.json'
        self.summary_path = folder / 'stage_summary_v2.json'
        self.state = None

    def __enter__(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock = ev.RunLock(self.folder)
        self.lock.__enter__()
        try:
            if self.config_path.is_file():
                saved = ev.read_json(self.config_path)
                require(saved.get('signature') == self.signature and saved.get('identity') == self.identity,
                        f'{self.folder}: these results were made with other code, data, model or settings and were not '
                        f'changed. To run this stage again from the start, move the folder elsewhere first.')
            else:
                others = sorted(p.name for p in self.folder.iterdir() if p.name != self.LOCK)
                require(not others, f'{self.folder}: unexpected files in a new stage folder: {others[:3]}')
                ev.write_json(self.config_path, {'identity': self.identity, 'signature': self.signature,
                                                 'created_utc': utc_now()})
            self.state = (ev.read_json(self.state_path) if self.state_path.is_file()
                          else {'signature': self.signature, 'status': 'NEW'})
            require(self.state.get('signature') == self.signature, f'{self.folder}: state file of another run.')
        except BaseException:
            self.lock.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, kind, error, trace):
        try:
            if error is not None and self.state is not None and self.state.get('status') != 'COMPLETE':
                self.state.update(status='STOPPED', error=f'{type(error).__name__}: {error}')
                ev.write_json(self.state_path, self.state)
        finally:
            self.lock.__exit__(None, None, None)

    def completed(self):
        """The saved summary of a finished stage after its files are checked, or None."""
        if self.state.get('status') != 'COMPLETE':
            return None
        require(d.sha256(self.summary_path) == self.state['summary_sha256'], f'{self.folder}: summary changed after the stage finished.')
        summary = ev.read_json(self.summary_path)
        for name, digest in summary['files_sha256'].items():
            require(d.sha256(self.folder / name) == digest, f'{self.folder}: {name} changed after the stage finished.')
        print(f'{self.folder.name}: already complete; {len(summary["files_sha256"])} files checked, nothing recomputed.', flush=True)
        return summary

    def save(self):
        self.state.update(status='RUNNING', error=None)
        ev.write_json(self.state_path, self.state)

    def finish(self, summary, files):
        files = sorted(set(files))
        summary = {**summary, 'signature': self.signature, 'finished_utc': utc_now(),
                   'files_sha256': {p.relative_to(self.folder).as_posix(): d.sha256(p) for p in files}}
        ev.write_json(self.summary_path, summary)
        self.state.update(status='COMPLETE', error=None, summary_sha256=d.sha256(self.summary_path))
        ev.write_json(self.state_path, self.state)
        return summary


# ---------------------------------------------------------------- the model and its references
def load_evaluation(root, label, info, project):
    """The accepted v2 evaluation: the same checkpoint, a validation reproduction PASS, and the test logits."""
    folder = root / EVALUATION
    summary_path = folder / 'evaluation_summary_v2.json'
    require(summary_path.is_file(), f'The accepted v2 evaluation is missing: {folder}')
    require(d.sha256(summary_path) == EVALUATION_SUMMARY_SHA, 'evaluation_summary_v2.json differs from the accepted v2 evaluation.')
    summary = ev.read_json(summary_path)
    require(summary['status'] == 'EVALUATION_COMPLETE', 'The v2 evaluation is not complete.')
    files = {}
    for name in ('evaluation_config_v2.json', 'predictions_v2.csv', 'validation_reproduction_v2.csv'):
        path = folder / name
        require(path.is_file() and d.sha256(path) == summary['artifacts_sha256'][name], f'{name} differs from the v2 evaluation summary.')
        files[name] = summary['artifacts_sha256'][name]
    config = ev.read_json(folder / 'evaluation_config_v2.json')
    model = config['models'][label]
    require(model['run'] == info['run'].name and model['variant'] == info['variant'] and
            model['selected_epoch'] == info['epoch'] and model['best_checkpoint_sha256'] == info['best_sha256'] and
            model['boundary_weight'] == tv.BOUNDARY_WEIGHT[info['method']],
            f'{label}: the checkpoint differs from the one in the accepted v2 evaluation.')
    require(config['aptos_data_sha256'] == project['source_sha256'], 'APTOS split/preprocessing records changed since the v2 evaluation.')
    reproduction = [r for r in summary['validation_reproduction'] if r['model'] == label]
    require(len(reproduction) == 1 and reproduction[0]['result'] == 'PASS', f'{label}: no validation reproduction PASS in the v2 evaluation.')
    rows = [r for r in d.read_csv(folder / 'predictions_v2.csv') if r['model'] == label and r['dataset'] == 'aptos_test']
    test = project['rows']['test']
    require([r['image_id'] for r in rows] == [r['id_code'] for r in test], f'{label}: the v2 test predictions do not cover the test split.')
    references = []
    for row, saved in zip(test, rows):
        logits = [float(saved[f'logit_{c}']) for c in range(5)]
        require(int(saved['label']) == int(row['diagnosis']) and int(saved['predicted']) == int(np.argmax(logits)),
                f'{row["id_code"]}: label or prediction in predictions_v2.csv is inconsistent.')
        references.append({'id_code': row['id_code'], 'label': int(row['diagnosis']), 'split_group_id': row['split_group_id'],
                           'output_sha256': project['processed'][row['id_code']]['output_sha256'], 'logits': logits})
    return {'folder': folder, 'files': files, 'test_references': references}


class ModelJob:
    """One v2 model and what its stages need. Everything is checked before any image is read."""

    def __init__(self, root, label, device, progress):
        require(label in MODELS, f'Unknown model {label!r}; choose one of: {", ".join(MODELS)}.')
        self.root, self.label, self.device, self.progress = root, label, device, progress
        progress.target = label
        self.project = d.load_project(root)
        weights, _ = e2.classifier.training_class_weights(self.project['rows']['train'])
        codes = {Path(m.__file__).name: d.sha256(Path(m.__file__)) for m in (*tv.t1.MODULES, tv.t1)}
        progress.reset(f'checking the {label} run records and checkpoint')
        self.info = e2.check_run(root, label, e2.MODELS[label], self.project, weights, codes, ev.runtime_versions())
        self.variant, self.method = self.info['variant'], self.info['method']
        self.boundary_weight = tv.BOUNDARY_WEIGHT[self.method]
        self.evaluation = load_evaluation(root, label, self.info, self.project)
        self.test_references = self.evaluation['test_references']
        self.code = code_files()
        self.loaded = None
        synthetic = self.info['synthetic']
        self.record = {'model': label, 'variant': self.variant, 'run': self.info['run'].name,
                       'selected_epoch': self.info['epoch'], 'epochs_completed': self.info['summary']['epochs_completed'],
                       'checkpoint_sha256': self.info['best_sha256'], 'superpixel_method': self.method,
                       'boundary_weight': self.boundary_weight,
                       'synthetic_manifest': None if synthetic is None else
                       {k: synthetic[k] for k in ('manifest', 'manifest_sha256', 'images', 'counts_by_grade')},
                       'reference_evaluation': EVALUATION, 'reference_evaluation_summary_sha256': EVALUATION_SUMMARY_SHA}
        self.base = {'version': VERSION, **self.record, 'aptos_data_sha256': self.project['source_sha256'],
                     'code_sha256': {p.name: h for p, h in self.code.items()}, 'versions': ev.runtime_versions(),
                     'device': device.type, 'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None}

    def model(self):
        """(model, checkpoint state, boundary weight stored in the checkpoint), loaded once."""
        if self.loaded is None:
            self.progress.stage = f'loading {self.label} (epoch {self.info["epoch"]})'
            model, state = e2.load_model(self.info, self.device)
            stored = torch.load(self.info['best_path'], map_location='cpu', weights_only=True)['boundary_weight']
            require(stored == self.boundary_weight, f'{self.label}: the checkpoint stores boundary weight {stored}, expected {self.boundary_weight}.')
            self.loaded = (model, state, float(stored))
        return self.loaded

    def check_frozen(self):
        if self.loaded is not None:
            xt.verify_frozen(self.loaded[0], self.loaded[1])

    def verify_inputs(self):
        """Records, checkpoints, evaluation files and code unchanged since the start."""
        for name, digest in self.project['source_sha256'].items():
            require(d.sha256(self.project['root'] / name) == digest, f'APTOS record changed during the run: {name}')
        for name, digest in self.info['file_sha256'].items():
            require(d.sha256(self.info['run'] / name) == digest, f'Training file changed during the run: {name}')
        for name, digest in self.evaluation['files'].items():
            require(d.sha256(self.evaluation['folder'] / name) == digest, f'Evaluation file changed during the run: {name}')
        for path, digest in self.code.items():
            require(d.sha256(path) == digest, f'Code changed during the run: {path.name}')

    def folder(self, stage):
        return self.root / OUTPUT / self.label / stage

    def identity(self, stage, **extra):
        return {**self.base, 'stage': stage, **extra}


def explain_sample(model, sample, boundary_weight):
    """attention_rollout_v1.explain_sample with the boundary weight as an argument (v1 fixes 2 for boundary-aware SLIC
    and 0 for plain SLIC); every other line is the v1 code."""
    require(boundary_weight == 0 or model.superpixel_method == 'boundary_slic', 'Plain SLIC uses boundary weight 0.')
    require(not any(m.training for m in model.modules()), 'Explanation requires eval mode.')
    require(not any(p.requires_grad for p in model.parameters()), 'Preview expects a frozen model.')
    device = next(model.parameters()).device
    with torch.no_grad():
        details = tr.bm.boundary_map(sample['rgb'], return_details=True)
        segmentation = tr.sp.segment_superpixels(details['lab'], details['boundary'][0], boundary_weight=boundary_weight)
        labels = segmentation['labels']
        cnn = sample['cnn'].unsqueeze(0).to(device)
        output = model(cnn, [labels], segmentation_method=model.superpixel_method, return_attention=True)
        plain = model(cnn, [labels], segmentation_method=model.superpixel_method, return_attention=False)
        torch.testing.assert_close(output['logits'], plain['logits'], atol=5e-4, rtol=5e-4)
        require(torch.equal(output['logits'].argmax(-1), plain['logits'].argmax(-1)),
                'Enabling attention return changed the predicted class.')
        error = float((output['logits'] - plain['logits']).abs().max())
        attentions = output['vit_attentions']
        require(len(attentions) == 4 and all(a.shape[1] == 4 for a in attentions), 'Expected four layers/four heads.')
        rolled = ar.attention_rollout(attentions, output['key_padding_mask'])
        mapped = ar.region_relevance(rolled['joint'][0, 0], output['token_region_ids'][0], labels)
        require(int(output['region_counts'][0]) == len(mapped['region_raw']), 'Region counts disagree.')
        np.testing.assert_allclose(ar.as_numpy(output['geometry'])[0, :len(mapped['areas'])],
                                   mapped['geometry'], atol=2e-6, rtol=0)
        logits = ar.as_numpy(output['logits'][0]).copy()
        probabilities = ar.as_numpy(output['logits'][0].double().softmax(-1)).copy()
        rgb = ar.as_numpy(sample['rgb']).transpose(1, 2, 0)
        rgb_uint8 = np.rint(rgb * 255).clip(0, 255).astype(np.uint8)
        evidence = {'rgb_uint8': rgb_uint8, 'labels': labels,
                    'layer_mean_attention': rolled['mean_attention'][:, 0],
                    'rollout_joint': rolled['joint'][0],
                    'token_region_ids': ar.as_numpy(output['token_region_ids'][0]).copy(),
                    'key_padding_mask': ar.as_numpy(output['key_padding_mask'][0]).copy(),
                    'logits': logits, 'probabilities': probabilities,
                    'label': np.asarray(sample['label'], dtype=np.int64), 'id_code': np.asarray(sample['id_code']),
                    'variant': np.asarray(model.variant), **{k: np.asarray(v) for k, v in mapped.items()}}
    record = {'id_code': sample['id_code'], 'label': int(sample['label']), 'prediction': int(np.argmax(logits)),
              'probabilities': probabilities.tolist(), 'regions': len(mapped['areas']),
              'cls_self_mass': mapped['cls_self_mass'], 'region_mass': mapped['region_mass'],
              'raw_score_min': float(mapped['region_raw'].min()), 'raw_score_max': float(mapped['region_raw'].max()),
              'zero_region_flow': mapped['zero_region_flow'], 'attention_return_max_logit_difference': error,
              'region_alignment': True, 'prediction_preserved': True}
    return evidence, record


def train_images(project, rows):
    """The fixed training images in the given order without augmentation, as in the v1 previews."""
    dataset = d.AptosDataset(project, 'train', verify_file_hash=True)
    dataset.rows = list(rows)
    dataset.augment = None
    return dataset


# ---------------------------------------------------------------- stages 1-3: the five fixed training images
def stage_rollout(job):
    name = STAGES[0]; out = job.folder(name); project = job.project
    chosen = ar.choose_train_rows(project)
    selected = [{'id_code': r['id_code'], 'diagnosis': int(r['diagnosis']),
                 'image_sha256': project['processed'][r['id_code']]['output_sha256']} for r in chosen]
    checks = ar.technical_checks()
    identity = job.identity(name, split='train', selected=selected, augmentation=False, method=ar.METHOD)
    with Stage(out, identity) as stage:
        done = stage.completed()
        if done is not None:
            return done
        entries = stage.state.setdefault('entries', [])
        require(len(entries) <= 5 and [e['id_code'] for e in entries] == [r['id_code'] for r in chosen[:len(entries)]],
                'Saved images do not match the fixed selection order.')
        for entry, row in zip(entries, chosen):
            require(entry['label'] == int(row['diagnosis']) and str(ar.load_saved_evidence(out, entry)['variant']) == job.variant,
                    'Saved rollout evidence differs.')
        initial, decoded = len(entries), 0
        job.progress.reset(f'{name}: 5 fixed training images', 5, initial)
        if initial < 5:
            tr.seed_runtime(f.SEED)
            model, _, weight = job.model()
            dataset = train_images(project, chosen)
            for index in range(initial, 5):
                row = chosen[index]
                job.progress.stage = f'{name} | {row["id_code"]} | grade {row["diagnosis"]}'
                sample = dataset[index]; decoded += 1
                require(sample['id_code'] == row['id_code'] and sample['split'] == 'train', 'Wrong image retrieved.')
                evidence, record = explain_sample(model, sample, weight)
                entries.append(ar.save_evidence(out, evidence, record))
                stage.save()
                job.progress.done = len(entries)
                print(f"{row['id_code']} | true {record['label']} | predicted {record['prediction']} | {record['regions']} "
                      f"superpixels | region alignment / prediction preserved: PASS", flush=True)
            job.check_frozen()
        job.verify_inputs()
        for row in selected:
            require(d.sha256(job.root / 'processed_images_384_v1' / (row['id_code'] + '.png')) == row['image_sha256'],
                    'Selected training PNG changed.')
        preview = ar.save_preview(out, job.label, entries)
        summary = {'status': 'ATTENTION_ROLLOUT_PREVIEW_COMPLETE', 'stage': name, **job.record, 'train_images': 5,
                   'train_PNGs_decoded_this_process': decoded, 'resumed_images': initial,
                   'validation_images_read': 0, 'test_images_read': 0, 'optimizer_steps': 0,
                   'parameters_and_BN_buffers_unchanged': True, 'technical_checks': checks, 'results': entries,
                   'method': ar.METHOD, 'sources': ar.SOURCES, 'preview_file': preview.name,
                   'visual_review': 'AWAITING_USER_REVIEW',
                   'limits': 'Five fixed training examples only; no explanation-quality or clinical-validity claim. '
                             'GAT-refined tokens mix neighbouring evidence.'}
        return stage.finish(summary, [preview] + [out / n for e in entries for n in e['files']])


def stage_relations(job, rollout):
    name = STAGES[1]; out = job.folder(name); source = job.folder(STAGES[0]); project = job.project
    chosen = ar.choose_train_rows(project)
    previous = rollout['results']
    require([e['id_code'] for e in previous] == [r['id_code'] for r in chosen], 'The rollout preview covers other images.')
    rollout_files = {f'{STAGES[0]}/{n}': h for e in previous for n, h in e['files'].items()}
    checks = gr.technical_checks(job.device)
    identity = job.identity(name, split='train', selected_ids=[r['id_code'] for r in chosen], method=gr.METHOD,
                            rollout_signature=rollout['signature'], rollout_files=rollout_files)
    with Stage(out, identity) as stage:
        done = stage.completed()
        if done is not None:
            return done
        entries = stage.state.setdefault('entries', [])
        require(len(entries) <= 5 and [e['id_code'] for e in entries] == [r['id_code'] for r in chosen[:len(entries)]],
                'Saved image order changed.')
        for entry, row, old in zip(entries, chosen, previous):
            require(entry['label'] == int(row['diagnosis']) and entry['target_class'] == old['prediction'] and
                    str(gr.load_evidence(out, entry)['variant']) == job.variant, 'Saved relation evidence differs.')
        initial, decoded = len(entries), 0
        job.progress.reset(f'{name}: 5 fixed training images', 5, initial)
        if initial < 5:
            tr.seed_runtime(f.SEED)
            model, _, _ = job.model()
            dataset = train_images(project, chosen)
            for index in range(initial, 5):
                row, old = chosen[index], previous[index]
                job.progress.stage = f'{name} | {row["id_code"]} | target grade {old["prediction"]}'
                saved = ar.load_saved_evidence(source, old)
                sample = dataset[index]; decoded += 1
                require(sample['id_code'] == row['id_code'] and sample['split'] == 'train', 'Wrong image retrieved.')
                rgb = to_uint8(sample)
                np.testing.assert_array_equal(rgb, saved['rgb_uint8'])
                arrays, record = gr.explain_relations(model, sample['cnn'].unsqueeze(0).to(job.device), saved['labels'])
                np.testing.assert_allclose(arrays['logits'], saved['logits'], atol=5e-4, rtol=5e-4)
                require(record['prediction'] == old['prediction'], 'Prediction differs from the saved rollout.')
                np.testing.assert_allclose(arrays['geometry'], saved['geometry'], atol=2e-6, rtol=0)
                record.update(id_code=sample['id_code'], label=sample['label'], exact_rollout_maps_reused=True)
                arrays.update(id_code=np.asarray(sample['id_code']), label=np.asarray(sample['label']),
                              variant=np.asarray(job.variant), rgb_uint8=rgb)
                entries.append(gr.save_evidence(out, arrays, record))
                stage.save()
                job.progress.done = len(entries)
                print(f"{row['id_code']} | target {record['target_class']} | pairs {record['physical_pairs']} | positive "
                      f"{record['positive_pairs']} negative {record['negative_pairs']} | gradient / alignment: PASS", flush=True)
            job.check_frozen()
        job.verify_inputs()
        preview = gr.save_preview(out, job.label, entries)
        summary = {'status': 'GAT_RELATIONS_PREVIEW_COMPLETE', 'stage': name, **job.record, 'train_images': 5,
                   'train_PNGs_decoded_this_process': decoded, 'resumed_images': initial,
                   'validation_images_read': 0, 'test_images_read': 0, 'optimizer_steps': 0,
                   'exact_rollout_segmentations_reused': True, 'parameters_and_BN_buffers_unchanged': True,
                   'parameter_gradients_accumulated': False, 'technical_checks': checks, 'method': gr.METHOD,
                   'sources': gr.SOURCES, 'results': entries, 'preview_file': preview.name,
                   'visual_review': 'AWAITING_USER_REVIEW',
                   'limits': 'Five fixed training cases only. Signed scores are local predicted-logit sensitivities; '
                             'they do not establish lesion localisation, causal contribution or a finite probability drop.'}
        return stage.finish(summary, [preview] + [out / n for e in entries for n in e['files']])


def stage_faithfulness(job, rollout, relations):
    name = STAGES[2]; out = job.folder(name)
    first, second = job.folder(STAGES[0]), job.folder(STAGES[1])
    chosen = ar.choose_train_rows(job.project)
    require(len(rollout['results']) == len(relations['results']) == len(chosen) == 5, 'Expected the five preview images.')
    snapshots, source_files = [], {}
    for row, old, entry in zip(chosen, rollout['results'], relations['results']):
        # faithfulness_v1.source_context checks, on the stage 1-2 evidence of this model
        require(row['id_code'] == old['id_code'] == entry['id_code'] and
                int(row['diagnosis']) == old['label'] == entry['label'] and
                old['prediction'] == entry['prediction'] == entry['target_class'], 'Source image/class mismatch.')
        rolled = ar.load_saved_evidence(first, old); related = gr.load_evidence(second, entry)
        for key in ('labels', 'rgb_uint8'):
            np.testing.assert_array_equal(rolled[key], related[key])
        require(str(related['variant']) == job.variant, 'Wrong cached variant.')
        np.testing.assert_allclose(related['logits'], rolled['logits'], atol=5e-4, rtol=5e-4)
        graph = tr.rag.build_region_graph(related['labels']); tr.rag.validate_graph(graph)
        require(graph['num_nodes'] == entry['regions'] and len(graph['undirected_edges']) == entry['physical_pairs'],
                'Saved graph counts differ.')
        for key, graph_key in (('pairs', 'undirected_edges'), ('areas', 'areas'), ('shared_border_lengths', 'boundary_lengths')):
            np.testing.assert_array_equal(related[key], graph[graph_key])
        recalculated = gr.aggregate_relations(related['alpha'], related['alpha_gradient'], related['edge_index'], graph)
        np.testing.assert_allclose(recalculated['pair_signed'], related['pair_signed'], atol=1e-12, rtol=1e-12)
        require(int(related['target_class']) == int(np.argmax(related['logits'])) == entry['target_class'], 'Wrong target.')
        require(np.isfinite(rolled['region_raw']).all() and (rolled['region_raw'] >= 0).all(), 'Invalid regional ranking.')
        spatial = f.spatial_profile(rolled['rgb_uint8'], rolled['labels'], graph)
        jobs = f.make_plan(row['id_code'], job.variant, rolled, related, graph, spatial)
        snapshots.append({'row': row, 'entry': entry, 'rolled': rolled, 'related': related,
                          'graph': graph, 'spatial': spatial, 'jobs': jobs})
        source_files.update({f'{STAGES[0]}/{n}': h for n, h in old['files'].items()})
        source_files.update({f'{STAGES[1]}/{n}': h for n, h in entry['files'].items()})
    checks = f.technical_checks()
    plan_hashes = {s['row']['id_code']: tr.fingerprint(s['jobs']) for s in snapshots}
    identity = job.identity(name, split='train', selected_ids=list(plan_hashes), protocol=f.protocol(),
                            plan_sha256=plan_hashes, source_files=source_files,
                            source_signatures={'rollout': rollout['signature'], 'relations': relations['signature']})
    with Stage(out, identity) as stage:
        done = stage.completed()
        if done is not None:
            return done
        payloads, payload_paths = [], []
        for snapshot in snapshots:
            image_id = snapshot['row']['id_code']
            plan_path = out / f'{image_id}_plan_v1.json'
            plan = {'signature': stage.signature, 'id_code': image_id, 'plan_sha256': plan_hashes[image_id], 'jobs': snapshot['jobs']}
            if plan_path.exists():
                require(f.load_payload(plan_path) == plan, 'Saved intervention plan differs.')
            else:
                f.save_payload(plan_path, plan)
            payload_path = out / f'{image_id}_state_v1.json'; payload_paths.append(payload_path)
            payloads.append(f.load_image_state(payload_path, stage.signature, plan_hashes[image_id], snapshot))
        initial = sum(len(p['results']) for p in payloads); total = sum(len(s['jobs']) for s in snapshots)
        decoded = forwards = computed = reused = 0
        job.progress.reset(f'{name}: {total} interventions on 5 training images', total, initial)
        stage.save()
        active = None
        try:
            if initial < total:
                tr.seed_runtime(f.SEED)
                model, _, _ = job.model()
                dataset = train_images(job.project, [s['row'] for s in snapshots])
            for index, (snapshot, payload, payload_path) in enumerate(zip(snapshots, payloads, payload_paths)):
                if len(payload['results']) == len(snapshot['jobs']):
                    if payload['status'] != 'COMPLETE':
                        payload['status'] = 'COMPLETE'; f.save_payload(payload_path, payload)
                    continue
                active = (payload, payload_path); image_id = snapshot['row']['id_code']
                job.progress.stage = f'{name} | {image_id} | original prediction and cached graph tail'
                sample = dataset[index]; decoded += 1
                require(sample['id_code'] == image_id and sample['split'] == 'train' and
                        int(sample['label']) == int(snapshot['row']['diagnosis']), 'Wrong image retrieved.')
                np.testing.assert_array_equal(to_uint8(sample), snapshot['rolled']['rgb_uint8'])
                runner = f.FrozenRunner(model, sample, snapshot)
                if payload['baseline_logits'] is None:
                    payload.update(baseline_logits=runner.baseline.tolist(), baseline_checks=runner.checks)
                else:
                    np.testing.assert_allclose(runner.baseline, payload['baseline_logits'], atol=5e-4, rtol=5e-4)
                    runner.baseline = np.asarray(payload['baseline_logits'], dtype=np.float64)
                payload['status'] = 'RUNNING'; f.save_payload(payload_path, payload)
                cache = {r['input_key']: {k: v for k, v in r.items() if k not in
                         ('job_id', 'input_key', 'reused_identical_intervention')} for r in payload['results']}
                for item in snapshot['jobs'][len(payload['results']):]:
                    job.progress.stage = f'{name} | {image_id} | {item["family"]} / {item["baseline"]} / {item["control"]}'
                    key = f.intervention_key(item); was_reused = key in cache
                    if not was_reused:
                        cache[key] = runner.execute(item); computed += 1
                    else:
                        reused += 1
                    record = {'job_id': item['job_id'], 'input_key': key, **cache[key], 'reused_identical_intervention': was_reused}
                    payload['results'].append(record)
                    try:
                        f.save_payload(payload_path, payload)
                    except BaseException:
                        payload['results'].pop()
                        raise
                    job.progress.done += 1
                forwards += runner.calls
                payload['status'] = 'COMPLETE'; f.save_payload(payload_path, payload)
                active = None
                print(f'{image_id} | {len(payload["results"])}/{len(snapshot["jobs"])} interventions | '
                      f'original target {snapshot["entry"]["target_class"]} | saved', flush=True)
            job.check_frozen()
        except BaseException:
            if active is not None:
                active[0]['status'] = 'STOPPED'
                try:
                    f.save_payload(active[1], active[0])
                except (OSError, KeyboardInterrupt):
                    pass
            raise
        job.verify_inputs()
        paths, image_summaries, comparison_rows = f.export_evidence(out, job.label, snapshots, payloads)
        paths += payload_paths + [out / f'{image_id}_plan_v1.json' for image_id in plan_hashes]
        summary = {'status': 'FAITHFULNESS_DIAGNOSTIC_COMPLETE', 'technical_status': 'PASS',
                   'faithfulness_status': 'EMPIRICAL_RESULTS_REVIEW_REQUIRED', 'stage': name, **job.record,
                   'protocol': f.protocol(), 'sources': f.SOURCES, 'train_images': len(snapshots),
                   'train_PNGs_decoded_this_process': decoded, 'validation_images_read': 0, 'test_images_read': 0,
                   'optimizer_steps': 0, 'total_experiments': total, 'resumed_experiments': initial,
                   'actual_interventions_this_process': computed, 'identical_interventions_reused_this_process': reused,
                   'neural_prediction_forwards_this_process_including_baseline_checks': forwards,
                   'parameters_and_BN_buffers_unchanged': True, 'original_partitions_and_graph_topologies_preserved': True,
                   'technical_checks': checks, 'images': image_summaries, 'comparisons': comparison_rows,
                   'limits': ['Five selected training cases only; not independent generalisation evidence.',
                              'Rankings fixed from the original model; original predicted class remains the target.',
                              'Pixel replacement can introduce out-of-distribution artefacts; two fills do not eliminate this.',
                              'No lesion ground truth or clinical validation.']}
        return stage.finish(summary, paths)


# ---------------------------------------------------------------- stage 4: all 524 APTOS test images
def make_snapshot(model, sample, row, reference, boundary_weight, variant):
    """xai_test_v1.make_snapshot with explain_sample (checkpoint boundary weight) and the model variant as arguments;
    the same two logit checks, made after both explanations and stopping with the image ID."""
    require(sample['id_code'] == row['id_code'] and sample['split'] == row['split'] == 'test' and
            int(sample['label']) == int(row['diagnosis']), 'Dataset returned the wrong test sample.')
    rolled, rollout_record = explain_sample(model, sample, boundary_weight)
    device = next(model.parameters()).device
    related, entry = gr.explain_relations(model, sample['cnn'].unsqueeze(0).to(device), rolled['labels'])
    try:
        error = max(xt.check_logits(rolled['logits'], reference['logits']), xt.check_logits(related['logits'], reference['logits']))
    except (AssertionError, ValueError) as exc:
        raise ValueError(f'{row["id_code"]}: the live logits differ from the accepted v2 evaluation by more than 5e-4 or give '
                         f'another grade (live {np.round(np.asarray(rolled["logits"], dtype=np.float64), 5).tolist()}, '
                         f'evaluation {np.round(np.asarray(reference["logits"], dtype=np.float64), 5).tolist()}); nothing was saved for this image.') from exc
    entry.update(id_code=row['id_code'], label=int(row['diagnosis']), original_evaluation_max_logit_error=error)
    graph = tr.rag.build_region_graph(rolled['labels']); tr.rag.validate_graph(graph)
    spatial = f.spatial_profile(rolled['rgb_uint8'], rolled['labels'], graph)
    jobs = f.make_plan(row['id_code'], variant, rolled, related, graph, spatial)
    return {'row': row, 'entry': entry, 'rollout_record': rollout_record, 'reference': reference,
            'rolled': rolled, 'related': related, 'graph': graph, 'spatial': spatial, 'jobs': jobs}


def save_test_figure(path, aggregated, label):
    """xai_test_v1.save_figure with the model name in the title (v1: 'A3')."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), squeeze=False)
    titles = ['GAT positive: logit/probability drop', 'GAT negative: logit/probability rise',
              'Rollout regions: mean fill, drop', 'Rollout regions: black fill, drop']
    for col, (family, baseline) in enumerate(xt.FAMILIES):
        for line, measure in enumerate(('logit', 'probability')):
            ax = axes[line, col]
            for control, colour, name in (('random_matched', '#2369a6', 'Matched random'),
                                          ('random_all', '#c06822', 'Uniform random')):
                data = sorted([r for r in aggregated if r['stratum'] == 'overall' and r['family'] == family and
                               r['fill'] == baseline and r['measure'] == measure and r['control'] == control],
                              key=lambda r: r['fraction'])
                x = np.asarray([r['fraction'] * 100 for r in data])
                val = lambda key: np.asarray([np.nan if r[key] is None else r[key] for r in data])
                ax.plot(x, val('paired_effect_median'), 'o-', color=colour, label=name, linewidth=1.5, markersize=4)
                if control == 'random_matched':
                    ax.fill_between(x, val('paired_effect_q25'), val('paired_effect_q75'), color=colour, alpha=.16,
                                    label='Matched: image IQR')
            ax.axhline(0, color='#666666', linewidth=.8, linestyle='--')
            ax.set_xticks([1, 5, 10, 20]); ax.grid(alpha=.2); ax.tick_params(labelsize=8)
            if line == 0:
                ax.set_title(titles[col], fontsize=10)
            else:
                ax.set_xlabel('Requested node/pair budget (%)', fontsize=9)
            ax.set_ylabel(f'Paired {measure} effect', fontsize=9)
    axes[0, 0].legend(fontsize=8, loc='best')
    fig.suptitle(f'{label} fixed test cohort: ranked effect minus mean random effect, per image', fontsize=13)
    fig.text(.5, .015, 'Lines: median across images. Band: interquartile range, not a confidence interval. '
             'Positive values favour ranked over that control.\nBudgets/signs/fills stay separate; see CSV for sample sizes, '
             'mean effects, exclusions and grade/correctness strata.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .075, 1, .95))
    temporary = path.with_name(path.stem + '.tmp.png')
    try:
        fig.savefig(temporary, dpi=160, facecolor='white')
        temporary.replace(path)
    finally:
        plt.close(fig)
        temporary.unlink(missing_ok=True)


def stage_test(job):
    name = STAGES[3]; out = job.folder(name); project = job.project
    rows, references = project['rows']['test'], job.test_references
    xt.validate_cohort(project, references)
    checks = xt.technical_checks()
    protocol = xt.protocol()
    protocol['baseline_check'] = ('compare all five original logits with the accepted v2 evaluation (predictions_v2.csv), '
                                  'atol=rtol=5e-4; argmax must agree')
    identity = job.identity(name, split='test', ids=[r['id_code'] for r in rows], protocol=protocol)
    with Stage(out, identity) as stage:
        done = stage.completed()
        if done is not None:
            return done
        out.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(out).free / 2**30
        require(free >= TEST_FREE_GB, f'Only {free:.1f} GB free; stage 4 needs about {TEST_FREE_GB:g} GB. Free some space, then run again.')
        stage.save()
        counters = dict(decoded=0, prepared=0, resumed=0, computed=0, reused=0, perturbation_and_baseline_forwards=0)
        images, comparisons, singles, paths = [], [], [], []
        dataset = None; timing = False
        job.progress.reset(f'{name}: {len(rows)} test images', len(rows), 0)
        for index, (row, reference) in enumerate(zip(rows, references)):
            folder = out / 'images' / row['id_code']
            manifest_path, payload_path = folder / 'original_manifest_v1.json', folder / 'intervention_state_v1.json'
            sample = None
            job.progress.job_done = job.progress.job_total = 0
            job.progress.stage = f'{row["id_code"]} | checking saved evidence'
            if manifest_path.is_file():
                snapshot, meta = xt.load_snapshot(folder, stage.signature, row, reference)
            else:
                require(not payload_path.exists(), 'Intervention state exists without its original evidence.')
                model, before, weight = job.model()
                if dataset is None:
                    dataset = d.AptosDataset(project, 'test', verify_file_hash=True)
                    require(dataset.augment is None and dataset.rows == rows, 'Unexpected test dataset/augmentation.')
                if not timing:
                    job.progress.phase_started, job.progress.initial, timing = time.perf_counter(), job.progress.done, True
                job.progress.stage = f'{row["id_code"]} | segmentation, rollout, GAT relations, intervention plan'
                sample = dataset[index]; counters['decoded'] += 1
                snapshot = make_snapshot(model, sample, row, reference, weight, job.variant)
                xt.verify_frozen(model, before)
                meta = xt.save_snapshot(folder, stage.signature, snapshot); counters['prepared'] += 1
            payload = f.load_image_state(payload_path, stage.signature, meta['plan_sha256'], snapshot)
            initial = len(payload['results']); counters['resumed'] += initial; job.progress.saved += initial
            if initial:
                xt.check_logits(payload['baseline_logits'], reference['logits'])
            if initial == len(snapshot['jobs']):
                require(payload.get('frozen_parameters_and_BN_verified') is True, 'Complete image lacks the final frozen-model check.')
            job.progress.job_done, job.progress.job_total = initial, len(snapshot['jobs'])
            if initial < len(snapshot['jobs']):
                model, before, _ = job.model()
                if dataset is None:
                    dataset = d.AptosDataset(project, 'test', verify_file_hash=True)
                    require(dataset.augment is None and dataset.rows == rows, 'Unexpected test dataset/augmentation.')
                if not timing:
                    job.progress.phase_started, job.progress.initial, timing = time.perf_counter(), job.progress.done, True
                if sample is None:
                    sample = dataset[index]; counters['decoded'] += 1
                xt.execute_image(model, before, sample, snapshot, payload, payload_path, job.progress, counters)
            elif payload['status'] != 'COMPLETE':
                payload['status'] = 'COMPLETE'; xt.save_payload(payload_path, payload)
            image_row, comparison, single = xt.image_tables(snapshot, payload)
            images.append(image_row); comparisons.extend(comparison); singles.extend(single)
            paths.extend([manifest_path, payload_path, folder / 'original_evidence_v1.npz', folder / 'intervention_plan_v1.json'])
            job.progress.done = len(images)
            if not timing:
                job.progress.initial = job.progress.done
            print(f'{row["id_code"]} | test {len(images)}/{len(rows)} | {len(payload["results"])} interventions | '
                  f'true {row["diagnosis"]}, predicted {snapshot["entry"]["target_class"]} | saved', flush=True)
            del snapshot, payload, sample
        job.progress.job_total = 0
        job.check_frozen()
        job.progress.stage = 'checking inputs and aggregating once per image'
        job.verify_inputs()
        for row in rows:
            require(d.sha256(job.root / 'processed_images_384_v1' / (row['id_code'] + '.png')) ==
                    project['processed'][row['id_code']]['output_sha256'], 'A test PNG changed.')
        require([r['id_code'] for r in images] == identity['ids'], 'Incomplete test coverage.')
        aggregated = xt.aggregate(comparisons, images)
        tables = {'xai_images_v1.csv': images, 'xai_image_comparisons_v1.csv': comparisons, 'xai_cohort_summary_v1.csv': aggregated}
        if singles:
            tables['xai_single_pairs_v1.csv'] = singles
        for table_name, table in tables.items():
            f.save_csv(out / table_name, table)
            paths.append(out / table_name)
        figure = out / 'xai_test_curves_v1.png'
        save_test_figure(figure, aggregated, job.label); paths.append(figure)
        cm = np.zeros((5, 5), dtype=np.int64)
        for reference in references:
            cm[reference['label'], int(np.argmax(reference['logits']))] += 1
        summary = {'status': 'TEST_XAI_EVALUATION_COMPLETE', 'technical_status': 'PASS',
                   'faithfulness_status': 'EMPIRICAL_RESULTS_REVIEW_REQUIRED', 'stage': name, **job.record,
                   'test_images': len(images), 'true_class_counts': [int(x) for x in cm.sum(1)],
                   'original_classification_metrics_from_reference_logits': ev.metrics_from_confusion(cm),
                   'original_evaluation_all_argmax_preserved': True,
                   'max_original_logit_difference': max(r['original_evaluation_max_logit_error'] for r in images),
                   'total_experiments': sum(r['experiments'] for r in images),
                   'resumed_experiments': counters['resumed'],
                   'new_experiments_this_process': counters['computed'] + counters['reused'],
                   'actual_interventions_this_process': counters['computed'],
                   'identical_interventions_reused_this_process': counters['reused'],
                   'test_PNGs_decoded_this_process': counters['decoded'],
                   'original_explanations_created_this_process': counters['prepared'],
                   'perturbation_and_baseline_prediction_forwards_this_process': counters['perturbation_and_baseline_forwards'],
                   'train_PNGs_decoded': 0, 'validation_PNGs_decoded': 0, 'optimizer_steps': 0,
                   'parameters_and_BN_buffers_unchanged': True, 'upstream_files_unchanged': True,
                   'original_partitions_targets_and_topologies_preserved': True, 'technical_checks': checks,
                   'protocol': protocol, 'sources': xt.SOURCES, 'limits': xt.LIMITS, 'images': images,
                   'overall_comparisons': [r for r in aggregated if r['stratum'] == 'overall'],
                   'all_grade_and_correctness_strata': 'xai_cohort_summary_v1.csv',
                   'elapsed_seconds_this_process': time.perf_counter() - STARTED,
                   'CUDA_peak_allocated_MiB': torch.cuda.max_memory_allocated(job.device) / 2**20 if job.device.type == 'cuda' else None}
        return stage.finish(summary, paths)


# ---------------------------------------------------------------- stages 5-6: IDRiD segmentation images
def load_segmentation_cohort(root, progress):
    """idrid_xai_v1.load_inputs with two differences, as in evaluate_v2.load_idrid: the records name the laptop folder
    C:\\CP2\\IDRiD\\processed_384_v1, so the folder is matched by its name and every file by its recorded SHA-256, and
    Pillow is recorded instead of required. The v1 anchor to the v1 A3 checkpoint is left out (the v2 model is
    anchored to the v2 evaluation). Nothing is decoded here."""
    logs = root / 'environment/data_audit/idrid_preprocessing_v1/aligned_384_v1'
    final = root / 'environment/data_audit/idrid_final_cohort_v1/final_aptos_idrid_v1'
    images, raw, sources = root / 'IDRiD/processed_384_v1', root / 'IDRiD/raw', {}
    names = ('idrid_segmentation_384_v1.csv', 'idrid_mask_manifest_384_v1.csv', 'idrid_preprocessing_config_v1.json',
             'idrid_preprocessing_files_v1.json', 'idrid_preprocessing_review_v1.csv')
    for path in (logs / 'idrid_preprocessing_summary_v1.json', *(logs / n for n in names),
                 final / 'idrid_segmentation_primary_v1.csv'):
        require(path.is_file(), f'IDRiD record not found: {path} (upload and unpack the IDRiD segmentation archive, v2/README.md).')
    summary = ie.read_json(ie.checked_file(logs / 'idrid_preprocessing_summary_v1.json', ie.PREPROCESS_SHA, sources))
    require(summary['segmentation'] == 81 and summary['processed_existing_masks'] == 363
            and summary['same_APTOS_RGB_function'] is True, 'Wrong accepted preprocessing summary.')
    statepath = logs / 'preprocessing_state_v1.json'
    state = ie.read_json(statepath)
    require(state['status'] == 'COMPLETE' and state['summary_sha256'] == ie.PREPROCESS_SHA
            and state['signature'] == summary['signature'], 'Preprocessing is not complete.')
    sources[statepath] = audit.sha_file(statepath)
    for name in names:
        ie.checked_file(logs / name, summary['output_sha256'][name], sources)
    cfg = ie.read_json(logs / names[2])
    require(ie.canonical({k: v for k, v in cfg.items() if k != 'signature'}) == cfg['signature'] == summary['signature'],
            'Preprocessing identity changed.')
    inventory = ie.read_json(logs / names[3])
    recorded = cfg['image_root']
    require(recorded == inventory['image_root'] and PureWindowsPath(recorded).parts[-2:] == ('IDRiD', 'processed_384_v1'),
            'IDRiD preprocessing image folder differs from the records.')
    fs = ie.read_json(ie.checked_file(final / 'idrid_final_cohort_summary_v1.json', ie.FINAL_COHORT_SHA, sources))
    name = 'idrid_segmentation_primary_v1.csv'
    original = d.read_csv(ie.checked_file(final / name, fs['output_sha256'][name], sources))
    rows = d.read_csv(logs / names[0]); masks = d.read_csv(logs / names[1])
    by_original = {r['sample_key']: r for r in original}
    require(len(rows) == len(original) == len(by_original) == 81 and
            {r['sample_key'] for r in rows} == set(by_original), 'Segmentation cohort changed.')
    require(Counter(r['official_split'] for r in rows) == {'training': 54, 'testing': 27}, 'Source partitions changed.')
    require(sum(r['dr_grade'] == '' for r in rows) == 78 and sum(bool(r['grading_sample_key']) for r in rows) == 3,
            'Known/unknown DR links changed; do not infer grades from IDs.')
    lookup = {(r['sample_key'], r['mask_type']): r for r in masks}
    require(len(masks) == len(lookup) == 405 and set(lookup) == {(k, t) for k in by_original for t in (*ix.LESIONS, 'OD')},
            'Mask manifest membership changed.')
    require(Counter(r['mask_type'] for r in masks if r['availability'] == 'present') ==
            {'MA': 81, 'HE': 80, 'EX': 81, 'SE': 40, 'OD': 81}, 'Present-mask counts changed.')
    require(Counter(r['availability'] for r in masks) == {'present': 363, 'absent_not_inferred': 42}, 'Mask availability changed.')
    issues = d.read_csv(logs / names[4])
    require(issues == [{'sample_key': 'segmentation/testing/IDRiD_61', 'mask_type': 'HE',
                        'issue': 'MASK_FOREGROUND_OUTSIDE_RGB_CROP', 'details': '48416'}], 'Unreviewed preprocessing issue.')
    progress.reset('verify IDRiD segmentation RGB and lesion masks (SHA-256, nothing decoded)', 81 + 2 * 282)
    for r in rows:
        key = r['sample_key']
        require(key == f"segmentation/{r['official_split']}/{r['canonical_id']}" and
                all(r.get(k) == v for k, v in by_original[key].items()), 'Segmentation provenance changed.')
        require(r['segmentation_primary'] == 'True' and r['primary_classification'] == r['sensitivity_classification'] == 'False',
                'Wrong cohort flags.')
        ix.geom_of(r)
        require(r['processed_rgb_path'] == 'rgb/' + key + '.png' and r['output_width'] == r['output_height'] == '384',
                'Unexpected RGB path/resolution.')
        require(inventory['image_files'][r['processed_rgb_path']] == r['processed_rgb_sha256'], 'RGB inventory mismatch.')
        ie.checked_file(ie.safe_path(images, r['processed_rgb_path']), r['processed_rgb_sha256'], sources); progress.done += 1
        for kind in (*ix.LESIONS, 'OD'):
            m = lookup[key, kind]
            require(m['role'] == ('anatomy' if kind == 'OD' else 'lesion') and
                    m['availability'] == r[kind + '_availability'] and m['original_mask_path'] == r[kind + '_mask_path'],
                    'Mask role/availability/link changed.')
            if m['availability'] != 'present':
                require(not m['original_mask_path'] and not m['processed_mask_path'], 'Missing mask was imputed.')
                continue
            require(all(int(m[k]) == int(r[k]) for k in ix.GEOMETRY), 'RGB/mask geometry differs.')
            require(m['processed_mask_path'] == 'masks/' + key + '_' + kind + '.png' and
                    inventory['image_files'][m['processed_mask_path']] == m['processed_mask_sha256'], 'Mask inventory mismatch.')
            if kind != 'OD':
                ie.checked_file(ie.safe_path(images, m['processed_mask_path']), m['processed_mask_sha256'], sources)
                ie.checked_file(ie.safe_path(raw, m['original_mask_path']), m['original_mask_sha256'], sources)
                progress.done += 2
    outside = [m for m in masks if m['availability'] == 'present' and int(m['positive_pixels_outside_crop']) > 0]
    require(len(outside) == 1 and outside[0]['sample_key'] == 'segmentation/testing/IDRiD_61'
            and outside[0]['mask_type'] == 'HE' and int(outside[0]['positive_pixels_outside_crop']) == 48416,
            'Crop-excluded annotation coverage changed.')
    return dict(root=images, raw=raw, rows=sorted(rows, key=lambda r: r['sample_key']), masks=lookup, sources=sources,
                summary=summary, recorded_image_root=recorded, pillow_at_preprocessing=cfg['pillow'])


def relative_sources(root, sources):
    return {Path(p).relative_to(root).as_posix(): h for p, h in sources.items()}


def idrid_one(output, ext, row, index, dataset, model, source_state, signature, progress, boundary_weight):
    """idrid_xai_v1.process_one with explain_sample (checkpoint boundary weight)."""
    begun = time.perf_counter(); progress.stage = 'rollout ' + row['sample_key']
    sample = dataset[index]
    device = next(model.parameters()).device
    ev.sync(device); start_forward = time.perf_counter()
    evidence, record = explain_sample(model, sample, boundary_weight)
    ev.sync(device); forward_seconds = time.perf_counter() - start_forward
    tr.assert_tree_equal(model.state_dict(), source_state)
    require(all(p.grad is None for p in model.parameters()), 'Unexpected model gradients.')
    progress.stage = 'score masks ' + row['sample_key']
    refs, displays, availability = ix.read_references(ext, row)
    scores, controls, ranked, random = ix.score_explanation(evidence, row, refs)
    folder = ix.receipt_path(output, row).parent; folder.mkdir(parents=True, exist_ok=True)
    stream = io.BytesIO(); np.savez_compressed(stream, **evidence, ranked_region_ids=ranked, random_region_permutations=random)
    path = folder / 'rollout_evidence_v1.npz'; audit.atomic_bytes(path, stream.getvalue())
    files = {path.relative_to(output).as_posix(): audit.sha_file(path)}
    for budget in ix.BUDGETS:
        path = folder / f'selected_regions_{budget:02d}pct_v1.png'
        selected = (np.isin(evidence['labels'], ranked[:math.ceil(len(ranked) * budget / 100)])
                    if not evidence['zero_region_flow'] else np.zeros_like(evidence['labels'], dtype=bool))
        audit.atomic_bytes(path, ix.png_bytes(selected.astype(np.uint8) * 255))
        files[path.relative_to(output).as_posix()] = audit.sha_file(path)
    if row['sample_key'] in ix.PREVIEWS:
        path = output / f"idrid_xai_preview_{row['official_split']}_{row['canonical_id']}.jpg"
        ix.save_preview(path, evidence, row, displays, ranked); files[path.name] = audit.sha_file(path)
    cuda = device.type == 'cuda'
    obj = dict(version=VERSION, signature=signature, input_row=row, record=record,
               known_dr_grade=int(row['dr_grade']) if row['dr_grade'] else None, mask_availability=availability,
               scores=scores, random_controls=controls, files=files, forward_seconds=forward_seconds,
               elapsed_seconds=time.perf_counter() - begun, model_forwards=2, original_lesion_masks_read=len(displays),
               processed_lesion_masks_read=len(displays), parameters_and_BN_buffers_unchanged=True,
               cuda_peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20 if cuda else 0.,
               cuda_peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20 if cuda else 0.)
    audit.save_json(ix.receipt_path(output, row), {**obj, 'payload_sha256': ie.canonical(obj)})
    return obj


def stage_idrid(job):
    name = STAGES[4]; out = job.folder(name)
    audit.load_libraries()
    require(pp.function_hash(audit.binary_mask_array) == pp.MASK_DECODER_SHA, 'Use the reviewed r3 IDRiD binary-mask decoder.')
    ext = load_segmentation_cohort(job.root, job.progress)
    protocol = {**ix.PROTOCOL,
                'model': f'{job.label}: v2 validation-selected epoch {job.record["selected_epoch"]}; frozen eval; existing '
                         f'rollout API; no optimiser or tuning',
                'superpixels': f'boundary-aware SLIC with the boundary weight stored in the checkpoint '
                               f'({job.boundary_weight:g}; the v1 stage used 2)'}
    identity = job.identity(name, protocol=protocol, idrid_sources=relative_sources(job.root, ext['sources']),
                            pillow=PIL.__version__, pillow_at_preprocessing=ext['pillow_at_preprocessing'],
                            recorded_image_root=ext['recorded_image_root'])
    pp.protect_output(out, [job.root / 'IDRiD', job.root / 'processed_images_384_v1', job.info['run'], job.root / EVALUATION,
                            job.root / 'environment/data_audit/idrid_preprocessing_v1',
                            job.root / 'environment/data_audit/idrid_final_cohort_v1'])
    with Stage(out, identity) as stage:
        done = stage.completed()
        if done is not None:
            return done
        records = []
        job.progress.reset(f'{name}: checking saved image commits', len(ext['rows']))
        for row in ext['rows']:
            records.append(ix.read_receipt(out, row, stage.signature)); job.progress.done += 1
        reused = sum(r is not None for r in records)
        stage.save()
        dataset = ix.SegmentationDataset(ext)
        if reused < len(records):
            tr.seed_runtime(f.SEED)
            model, state, weight = job.model()
            job.progress.reset(f'{name}: {len(records)} IDRiD segmentation images', len(records), reused)
            for index, row in enumerate(ext['rows']):
                if records[index] is not None:
                    continue
                records[index] = idrid_one(out, ext, row, index, dataset, model, state, stage.signature, job.progress, weight)
                job.progress.done += 1
                print(f"{row['sample_key']} | committed {job.progress.done}/{len(records)} | "
                      f"masks {records[index]['original_lesion_masks_read']}/4", flush=True)
            tr.assert_tree_equal(model.state_dict(), state)
        ie.verify_unchanged(ext['sources'], job.progress)
        job.verify_inputs()
        rows, randoms, pairs, comparison = ix.aggregate(records)
        paths = []
        for table_name, data in (('idrid_xai_per_image_v1.csv', rows), ('idrid_xai_random_controls_v1.csv', randoms),
                                 ('idrid_xai_paired_random_v1.csv', pairs), ('idrid_xai_comparison_v1.csv', comparison)):
            if not data:   # no invented rows if every explanation had zero flow
                audit.save_csv(out / table_name, [], ['sample_key', 'status'])
            else:
                ix.write_table(out, table_name, data)
            paths.append(out / table_name)
        predictions = [dict(sample_key=r['input_row']['sample_key'], official_split=r['input_row']['official_split'],
                            known_dr_grade=r['known_dr_grade'], predicted_grade=r['record']['prediction'],
                            **{f'probability_{i}': p for i, p in enumerate(r['record']['probabilities'])},
                            regions=r['record']['regions'], zero_region_flow=r['record']['zero_region_flow'],
                            attention_return_max_logit_difference=r['record']['attention_return_max_logit_difference'])
                       for r in records]
        ix.write_table(out, 'idrid_xai_predictions_v1.csv', predictions); paths.append(out / 'idrid_xai_predictions_v1.csv')
        inventory = {ix.receipt_path(out, r['input_row']).relative_to(out).as_posix():
                     audit.sha_file(ix.receipt_path(out, r['input_row'])) for r in records}
        for r in records:
            inventory.update(r['files'])
        audit.save_json(out / 'idrid_xai_files_v1.json', inventory); paths.append(out / 'idrid_xai_files_v1.json')
        audit.save_json(out / 'method_sources_v1.json', ix.SOURCES); paths.append(out / 'method_sources_v1.json')
        paths += [out / rel for rel in inventory]
        summary = dict(status='IDRID_XAI_LOCALISATION_COMPLETE', stage=name, **job.record, images=len(records),
                       source_partitions=dict(Counter(r['input_row']['official_split'] for r in records)),
                       known_dr_grades=sum(r['known_dr_grade'] is not None for r in records),
                       unknown_dr_grades=sum(r['known_dr_grade'] is None for r in records), protocol=protocol,
                       preprocessing_review={**ie.PREPROCESS_REVIEW, 'localisation_disposition': 'All original lesion annotations '
                                             'retained in native-domain denominator, including the 48416-pixel IDRiD_61 HE stripe.'},
                       primary_budget_results=[r for r in comparison if r['official_source_partition'] == 'all' and r['primary_budget']],
                       image_commits_reused_this_process=reused, processed_RGB_decoded_this_process=dataset.decoded,
                       model_forwards_this_process=2 * dataset.decoded,
                       original_lesion_masks_in_committed_images=sum(r['original_lesion_masks_read'] for r in records),
                       absent_lesion_masks_not_imputed=sum(x['availability'] != 'present' for r in records for x in r['mask_availability']),
                       zero_region_flow_images=sum(r['record']['zero_region_flow'] for r in records),
                       per_image_scoring_rows=len(rows), random_control_rows=len(randoms), optimizer_steps=0,
                       APTOS_RGB_decoded=0, IDRiD_grading_RGB_decoded=0, optic_disc_masks_scored=0,
                       parameters_and_BN_buffers_unchanged=True, upstream_files_unchanged=True,
                       committed_image_seconds=sum(r['elapsed_seconds'] for r in records),
                       pillow=PIL.__version__, pillow_at_preprocessing=ext['pillow_at_preprocessing'],
                       conclusion='Execution complete; localisation results still require interpretation. No localisation '
                                  'quality pass threshold is asserted.')
        return stage.finish(summary, paths)


def boundary_segmentations(rgb, index, progress, weights):
    """idrid_boundary_quality_v1.generate_segmentations with the two boundary weights as an argument (v1: 0 and 2)."""
    require(rgb.dtype == np.uint8 and rgb.shape == (384, 384, 3), 'Expected RGB384 uint8.')
    tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div_(255)
    before = tensor.clone(); start = time.perf_counter()
    with torch.no_grad():
        details = bq.bm.boundary_map(tensor, return_details=True)
    common_seconds = time.perf_counter() - start
    result = {}; order = bq.METHODS if index % 2 == 0 else bq.METHODS[::-1]
    for method in order:
        def tick(i, n):
            progress.stage = f'{method} iteration {i}/{n}'
        with torch.no_grad():
            got = bq.sp.segment_superpixels(details['lab'], details['boundary'][0], boundary_weight=weights[method], progress=tick)
        bq.sp.validate_regions(got)
        result[method] = got
    require(torch.equal(tensor, before), 'Segmentation modified the input RGB.')
    return result, details['boundary'][0].cpu().numpy(), common_seconds, list(order)


def boundary_one(output, ext, row, index, signature, progress, weights):
    """idrid_boundary_quality_v1.process_one with boundary_segmentations (weights 0 and 50)."""
    begun = time.perf_counter(); progress.stage = 'read RGB ' + row['sample_key']
    blob = ie.safe_path(ext['root'], row['processed_rgb_path']).read_bytes()
    require(hashlib.sha256(blob).hexdigest() == row['processed_rgb_sha256'], 'RGB changed before decoding.')
    with Image.open(io.BytesIO(blob)) as im:
        im.load(); require(im.format == 'PNG' and im.mode == 'RGB' and im.size == (384, 384), 'Invalid RGB file.')
        rgb = np.asarray(im).copy()
    # Annotation decoding happens strictly after both methods have generated labels.
    result, boundary, common_seconds, order = boundary_segmentations(rgb, index, progress, weights)
    progress.stage = 'score annotations ' + row['sample_key']
    refs, masks, availability = bq.load_references(ext, row)
    scores, diagnostics, near = bq.score_maps(result, refs, row)
    folder = bq.receipt_path(output, row).parent; folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'superpixel_evidence_v1.npz'; stream = io.BytesIO()
    np.savez_compressed(stream, slic_labels=result['slic']['labels'], boundary_slic_labels=result['boundary_slic']['labels'],
                        boundary_strength=boundary)
    audit.atomic_bytes(path, stream.getvalue()); files = {path.relative_to(output).as_posix(): audit.sha_file(path)}
    if row['sample_key'] in bq.PREVIEWS:
        path = output / f"idrid_boundary_preview_{row['official_split']}_{row['canonical_id']}.jpg"
        bq.save_preview(path, rgb, result, masks, near, scores, row); files[path.name] = audit.sha_file(path)
    obj = dict(version=VERSION, signature=signature, input_row=row, scores=scores, diagnostics=diagnostics,
               mask_availability=availability, masks_decoded_each_domain=len(masks), files=files, method_order=order,
               boundary_weights=weights, common_Lab_boundary_seconds=common_seconds,
               elapsed_seconds=time.perf_counter() - begun, model_forwards=0, optimizer_steps=0)
    audit.save_json(bq.receipt_path(output, row), {**obj, 'payload_sha256': ie.canonical(obj)})
    return obj


def run_boundary(root, progress):
    """Stage 6: idrid_boundary_quality_v1 with boundary weights 0 and 50 (v2) instead of 0 and 2. No model."""
    progress.target = BOUNDARY
    out = root / OUTPUT / BOUNDARY_FOLDER
    audit.load_libraries()
    require(pp.function_hash(audit.binary_mask_array) == pp.MASK_DECODER_SHA, 'Reviewed mask decoder differs.')
    ext = load_segmentation_cohort(root, progress)
    weights = dict(tv.BOUNDARY_WEIGHT)
    require(set(weights) == set(bq.METHODS) and weights['slic'] == 0, 'Unexpected boundary weights.')
    protocol = {**bq.PROTOCOL,
                'algorithm': f'Existing shared SLIC-style routine used in CP2; boundary multiplier 0 versus '
                             f'{weights["boundary_slic"]:g} (the v2 weight; the v1 stage compared 0 with 2); no substitute '
                             f'segmentation library'}
    code = code_files()
    identity = {'version': VERSION, 'stage': '6_boundary_quality', 'protocol': protocol, 'boundary_weights': weights,
                'superpixel_settings': bq.sp.SETTINGS, 'boundary_settings': bq.bm.SETTINGS,
                'idrid_sources': relative_sources(root, ext['sources']), 'code_sha256': {p.name: h for p, h in code.items()},
                'pillow_at_preprocessing': ext['pillow_at_preprocessing'], 'recorded_image_root': ext['recorded_image_root'],
                'runtime': {**ev.runtime_versions(), 'pillow': PIL.__version__, 'device': 'cpu',
                            'torch_threads': torch.get_num_threads()}}
    pp.protect_output(out, [root / 'IDRiD', root / 'processed_images_384_v1',
                            root / 'environment/data_audit/idrid_preprocessing_v1',
                            root / 'environment/data_audit/idrid_final_cohort_v1'])
    with Stage(out, identity) as stage:
        done = stage.completed()
        if done is not None:
            return done
        records = []
        progress.reset('6_boundary_quality: checking saved image commits', len(ext['rows']))
        for row in ext['rows']:
            records.append(bq.read_receipt(out, row, stage.signature)); progress.done += 1
        reused = sum(r is not None for r in records); decoded = 0
        stage.save()
        progress.reset('6_boundary_quality: two segmentations per image', len(records), reused)
        for index, row in enumerate(ext['rows']):
            if records[index] is not None:
                continue
            records[index] = boundary_one(out, ext, row, index, stage.signature, progress, weights)
            decoded += 1; progress.done += 1
            a, b = [records[index]['diagnostics'][m]['actual_regions'] for m in bq.METHODS]
            print(f"{row['sample_key']} | saved {progress.done}/{len(records)} | SLIC regions {a} | "
                  f"boundary-SLIC (weight {weights['boundary_slic']:g}) regions {b}", flush=True)
        ie.verify_unchanged(ext['sources'], progress)
        for path, digest in code.items():
            require(d.sha256(path) == digest, f'Code changed during the run: {path.name}')
        rows, paired, comparison = bq.aggregate(records)
        paths = []
        for table_name, data in (('idrid_boundary_per_image_v1.csv', rows), ('idrid_boundary_paired_v1.csv', paired),
                                 ('idrid_boundary_comparison_v1.csv', comparison)):
            ix.write_table(out, table_name, data); paths.append(out / table_name)
        diagnostics = [dict(sample_key=r['input_row']['sample_key'], method=m,
                            **{k: v for k, v in r['diagnostics'][m].items() if k != 'generation_stats'},
                            common_Lab_boundary_seconds=r['common_Lab_boundary_seconds'],
                            run_order=r['method_order'].index(m) + 1) for r in records for m in bq.METHODS]
        ix.write_table(out, 'idrid_boundary_region_counts_v1.csv', diagnostics)
        paths.append(out / 'idrid_boundary_region_counts_v1.csv')
        inventory = {bq.receipt_path(out, r['input_row']).relative_to(out).as_posix():
                     audit.sha_file(bq.receipt_path(out, r['input_row'])) for r in records}
        for r in records:
            inventory.update(r['files'])
        for table_name, obj in (('idrid_boundary_files_v1.json', inventory), ('method_sources_v1.json', bq.SOURCES)):
            audit.save_json(out / table_name, obj); paths.append(out / table_name)
        paths += [out / rel for rel in inventory]
        counts = {m: dict(min=min(r['diagnostics'][m]['actual_regions'] for r in records),
                          max=max(r['diagnostics'][m]['actual_regions'] for r in records),
                          mean=float(np.mean([r['diagnostics'][m]['actual_regions'] for r in records]))) for m in bq.METHODS}
        summary = dict(status='IDRID_BOUNDARY_QUALITY_COMPLETE', stage='6_boundary_quality', version=VERSION,
                       images=len(records), source_partitions=dict(Counter(r['input_row']['official_split'] for r in records)),
                       protocol=protocol, boundary_weights=weights, target_regions=256, actual_regions=counts,
                       primary_tolerance_results=[r for r in comparison if r['primary_tolerance'] and r['official_source_partition'] == 'all'],
                       image_commits_reused_this_process=reused, RGB_decoded_this_process=decoded,
                       segmentations_this_process=2 * decoded, logical_segmentations=2 * len(records),
                       per_image_rows=len(rows), paired_rows=len(paired), comparison_rows=len(comparison),
                       classifier_constructed=False, checkpoints_loaded=0, model_forwards=0, optimizer_steps=0,
                       APTOS_RGB_decoded=0, IDRiD_grading_RGB_decoded=0, optic_disc_masks_scored=0,
                       upstream_files_unchanged=True, committed_image_seconds=sum(r['elapsed_seconds'] for r in records),
                       runtime=identity['runtime'],
                       conclusion='Execution complete; interpret the paired scores, actual region counts, density and '
                                  'resolution limits. No quality pass threshold asserted.')
        return stage.finish(summary, paths)


# ---------------------------------------------------------------- results archive and printout
def pack(root, target, folders):
    """The stage summaries, tables, figures and preview evidence in one tar; per-image evidence folders stay here."""
    base = root / OUTPUT
    archive = base / f'{target}_results.tar'
    temporary = archive.with_name(archive.name + '.tmp')
    try:
        with tarfile.open(temporary, 'w') as tar:
            for folder in folders:
                for path in sorted(folder.rglob('*')):
                    if path.is_file() and 'images' not in path.relative_to(folder).parts and path.name != Stage.LOCK:
                        tar.add(path, arcname=path.relative_to(base).as_posix())
        temporary.replace(archive)
    finally:
        temporary.unlink(missing_ok=True)
    return archive


def fmt(value, digits=3):
    return '  -  ' if value is None else f'{value:.{digits}f}'


def print_model_results(test, idrid):
    print('\nTEST XAI (all test images) | 10% budget | ranked minus matched random, per image | median [share > 0]')
    for family, fill in xt.FAMILIES:
        for measure in ('probability', 'logit'):
            row = next(r for r in test['overall_comparisons'] if r['family'] == family and r['fill'] == fill and
                       r['fraction'] == .10 and r['control'] == 'random_matched' and r['measure'] == measure)
            print(f'  {family:13s} {fill:5s} {measure:11s} {fmt(row["paired_effect_median"], 4)} '
                  f'[{fmt(row["paired_effect_proportion_positive"], 2)}] | images {row["n_paired_images"]}')
    print('IDRiD LOCALISATION | top 10% regions | full 384 canvas | macro mean over images with that lesion type')
    for r in idrid['primary_budget_results']:
        if r['domain'] == 'canvas_384':
            print(f"  {r['target']:13s} n={r['scored_positive_images']:2d}/{r['total_images']} | Dice {fmt(r['macro_mean_dice'], 4)} | "
                  f"IoU {fmt(r['macro_mean_iou'], 4)} | component hit {fmt(r['macro_mean_component_hit_rate'], 4)} | "
                  f"random-region Dice {fmt(r['random_macro_mean_dice'], 4)}")


def print_boundary_results(summary):
    print('\nBOUNDARY QUALITY | tolerance 2 px | full 384 canvas | macro mean recall over images')
    for r in summary['primary_tolerance_results']:
        if r['domain'] == 'canvas_384':
            print(f"  {r['target']:13s} n={r['paired_scored_images']:2d}/{r['total_images']} | SLIC {fmt(r['slic_macro_mean_recall'], 4)} | "
                  f"boundary-SLIC {fmt(r['boundary_slic_macro_mean_recall'], 4)} | paired difference "
                  f"{fmt(r['mean_paired_difference'], 4)} | wins/ties/losses {r['guided_wins']}/{r['ties']}/{r['guided_losses']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('target', choices=(*MODELS, BOUNDARY))
    parser.add_argument('--root', type=Path, default=PROJECT_ROOT, help='project root (default: folder above v2/)')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--check-only', action='store_true', help='check the inputs only; no image decoded, nothing written')
    args = parser.parse_args()
    try:
        root = args.root.resolve()
        check_v1_code()
        torch.set_num_threads(min(4, torch.get_num_threads()))
        with Progress() as progress:
            if args.target == BOUNDARY:
                if args.check_only:
                    load_segmentation_cohort(root, progress)
                    print('\nCHECK ONLY: PASS | IDRiD records and 81 images with 282 lesion masks match | nothing written')
                    return 0
                summary = run_boundary(root, progress)
                archive = pack(root, BOUNDARY_FOLDER, [root / OUTPUT / BOUNDARY_FOLDER])
                print_boundary_results(summary)
            else:
                require(args.device != 'cuda' or torch.cuda.is_available(), 'CUDA unavailable.')
                device = torch.device('cuda' if args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available()) else 'cpu')
                tr.seed_runtime(f.SEED)   # deterministic kernels and no TF32, as in v1
                job = ModelJob(root, args.target, device, progress)
                r = job.record
                print(f'{r["model"]} | {r["variant"]} | {r["run"]} | epoch {r["selected_epoch"]} of {r["epochs_completed"]} | '
                      f'boundary weight {r["boundary_weight"]:g} | run records, selection rule, strict load, '
                      f'v2 evaluation anchor: PASS', flush=True)
                if args.check_only:
                    print('\nCHECK ONLY: PASS | no image decoded, nothing written')
                    return 0
                rollout = stage_rollout(job)
                relations = stage_relations(job, rollout)
                stage_faithfulness(job, rollout, relations)
                test = stage_test(job)
                idrid = stage_idrid(job)
                archive = pack(root, job.label, [job.folder(s) for s in STAGES])
                print_model_results(test, idrid)
        print(f'\nXAI COMPLETE | {args.target} | elapsed {ev.clock(time.perf_counter() - STARTED)}')
        print(f'Download: {archive} ({archive.stat().st_size / 2**20:.1f} MB)')
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        print(f'\nXAI STOPPED | {type(exc).__name__}: {exc}', flush=True)
        print('Committed work is kept. Fix the reported issue, then run the same command again to continue.', flush=True)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1


if __name__ == '__main__':
    raise SystemExit(main())
