"""Upload check before grading: is the image similar to the training fundus photographs?

Method (Sun, Ming, Zhu and Li, 2022, "Out-of-distribution detection with deep
nearest neighbors", ICML, PMLR 162, 20827-20840):
  * feature = L2-normalised penultimate representation of the frozen A3 model
    (the final normalised ViT CLS vector that enters the 5-grade layer);
  * score = Euclidean distance to the k-th nearest training feature;
  * threshold chosen on in-distribution data only, so that a fixed share of the
    validation images is kept; no out-of-distribution image is used to set it.
An image with a score above the threshold is not graded.

k: Sun et al. scale k with the size of the training set (k = 1000 for the
1.28 million ImageNet images, and k = 1000 x the sampled fraction when only part
of the training set is used). For the 2,453 APTOS training images this gives
1000 x 2453 / 1281167 = 1.9, so k = 2.

The bank and threshold are built once by gate_build.py and checked on loading.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

K = 2
RETAIN = 0.95
FEATURE_DIM = 256
TRAIN_COUNT = 2453
VALIDATION_COUNT = 527
FOLDER = Path('environment/data_audit/retina_ui_v2/gate_v1')
BANK_NAME = 'gate_bank_v1.npz'
SUMMARY_NAME = 'gate_summary_v1.json'
BUILD_STATUS = 'GATE_BUILD_COMPLETE'
MESSAGE = ('This image does not look like the colour fundus photographs the model was trained on, '
           'so no grade is shown. Choose a colour photograph of the retina.')


class GateError(ValueError):
    """The upload check is missing, incomplete or does not match this model and code."""


def text_sha(path):
    """SHA-256 of a text file with line endings normalised, so a Windows checkout gives the same value."""
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cls_feature(engine, rgb):
    """L2-normalised final CLS vector and the five logits of the frozen A3 for one 384 x 384 model input.

    Same steps as attention_rollout_v1.explain_sample: boundary map and boundary-aware
    SLIC (boundary weight 2) on the RGB tensor, then one forward pass without attention.
    """
    rgb = np.asarray(rgb)
    if rgb.shape != (384, 384, 3) or rgb.dtype != np.uint8:
        raise ValueError('The model input must be a 384 x 384 RGB uint8 image.')
    ar = engine.ar
    torch, tr = ar.torch, ar.tr
    device = next(engine.model.parameters()).device
    x = engine.to_rgb(Image.fromarray(rgb)).contiguous()
    cnn = engine.normalise(x).unsqueeze(0).to(device)
    with torch.no_grad():
        details = tr.bm.boundary_map(x, return_details=True)
        labels = tr.sp.segment_superpixels(details['lab'], details['boundary'][0], boundary_weight=2.)['labels']
        output = engine.model(cnn, [labels], segmentation_method='boundary_slic', return_attention=False)
    cls = output['cls'][0].detach().double().cpu().numpy()
    logits = output['logits'][0].detach().double().cpu().numpy()
    norm = float(np.linalg.norm(cls))
    if cls.shape != (FEATURE_DIM,) or logits.shape != (5,) or not np.isfinite(cls).all() \
            or not np.isfinite(logits).all() or not norm > 0:
        raise ValueError('Invalid CLS vector or logits.')
    return cls / norm, logits


def kth_distance(feature, bank, k=K):
    """Distance from one normalised feature to its k-th nearest row of the bank."""
    feature = np.asarray(feature, dtype=np.float64)
    bank = np.asarray(bank, dtype=np.float64)
    if bank.ndim != 2 or feature.shape != (bank.shape[1],) or not 1 <= k <= bank.shape[0]:
        raise ValueError('Feature and bank shapes do not match.')
    distances = np.sqrt(((bank - feature[None, :]) ** 2).sum(axis=1))
    return float(np.partition(distances, k - 1)[k - 1])


def threshold_from(validation_scores, retain=RETAIN):
    """Smallest score that keeps at least `retain` of the validation images (score <= threshold is kept).

    This is the ceil(retain x n)-th smallest score; for n = 527 and 95% it is the 501st.
    """
    scores = np.sort(np.asarray(validation_scores, dtype=np.float64))
    if scores.ndim != 1 or scores.size == 0 or not np.isfinite(scores).all():
        raise ValueError('Invalid validation scores.')
    percent = round(retain * 100)
    needed = (percent * scores.size + 99) // 100
    return float(scores[needed - 1])


def frozen_state_check(engine):
    engine.ar.tr.assert_tree_equal(engine.model.state_dict(), engine.source_state)
    if any(p.grad is not None or p.requires_grad for p in engine.model.parameters()) or \
            any(m.training for m in engine.model.modules()):
        raise ValueError('Frozen model state changed.')


class Gate:
    def __init__(self, train_features, threshold, summary):
        self.train_features = np.asarray(train_features, dtype=np.float64)
        self.threshold = float(threshold)
        self.summary = summary

    @classmethod
    def load(cls, root, checkpoint_sha):
        folder = Path(root) / FOLDER
        summary_path, bank_path = folder / SUMMARY_NAME, folder / BANK_NAME
        if not summary_path.is_file() or not bank_path.is_file():
            raise GateError('The upload check has not been built. From the CP2 root, run '
                            'python retina_ui_v2/gate_build.py.')
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        checks = (
            (summary.get('status') == BUILD_STATUS, 'The upload check build is incomplete.'),
            (summary.get('checkpoint_sha256') == checkpoint_sha, 'The upload check was built for another checkpoint.'),
            (summary.get('code_sha256', {}).get('fundus_gate.py') == text_sha(__file__),
             'fundus_gate.py changed after the upload check was built. Rebuild it.'),
            (summary.get('k') == K and summary.get('retain') == RETAIN, 'Upload check settings differ.'),
            (summary.get('bank_sha256') == file_sha(bank_path), 'The upload check bank file changed.'),
        )
        for ok, message in checks:
            if not ok:
                raise GateError(message)
        with np.load(bank_path, allow_pickle=False) as data:
            train = np.asarray(data['train_features'])
            validation = np.asarray(data['validation_scores'], dtype=np.float64)
            train_ids, validation_ids = list(data['train_ids']), list(data['validation_ids'])
        norms = np.linalg.norm(train.astype(np.float64), axis=1)
        threshold = threshold_from(validation)
        checks = (
            (train.shape == (TRAIN_COUNT, FEATURE_DIM) and train.dtype == np.float32, 'Unexpected bank shape.'),
            (len(train_ids) == TRAIN_COUNT == len(set(train_ids)), 'Unexpected training IDs in the bank.'),
            (validation.shape == (VALIDATION_COUNT,) and len(set(validation_ids)) == VALIDATION_COUNT,
             'Unexpected validation scores in the bank.'),
            (not set(train_ids) & set(validation_ids), 'Training and validation IDs overlap.'),
            (np.isfinite(train).all() and np.abs(norms - 1).max() < 1e-5, 'Bank features are not normalised.'),
            (threshold == summary.get('threshold'), 'The stored threshold does not match the validation scores.'),
        )
        for ok, message in checks:
            if not ok:
                raise GateError(message)
        return cls(train, threshold, summary)

    def score(self, feature):
        return kth_distance(feature, self.train_features)

    def check(self, engine, rgb):
        """Score one prepared model input; the frozen model is checked after the forward pass."""
        with engine.lock:
            feature, logits = cls_feature(engine, rgb)
            frozen_state_check(engine)
        score = self.score(feature)
        return {'score': score, 'threshold': self.threshold, 'accepted': score <= self.threshold,
                'prediction_if_graded': int(np.argmax(logits))}

    def startup_record(self):
        keys = ('threshold', 'k', 'retain', 'bank_sha256', 'created_utc')
        return {'upload_check': {k: self.summary.get(k) for k in keys}}
