r"""Make the 512 x 512 training images for the LoRA fine-tuning (synthesis stage).

Run on the laptop from the project root (C:\CP2), where the APTOS originals are:

    python v2/synthesis/prepare_512.py

For each of the 2,453 TRAINING images (validation and test images are not read):
  * crop box from the v1 function preview_preprocessing_v1.preprocess (non-black content with any
    channel > 7, margin 1% of the longer side, 25% fallback), checked against the box recorded in the
    v1 preprocessing manifest;
  * the crop centred on a black square as in v1, then resized to 512 x 512 with Pillow LANCZOS;
  * check: the same square resized to 384 equals the v1 function's output and the stored
    processed_images_384_v1/<id>.png pixel for pixel, so each 512 image comes from exactly the square
    of its v1 training image.
Outputs, inside environment/ (git ignores it, so the images cannot be committed by mistake):
  environment/synthesis_v2/images_512/<id>.png
  environment/synthesis_v2/images_512_manifest.csv   one row per image: grade, crop box, padding, SHA-256
  environment/synthesis_v2/images_512_summary.json
The v1 files and folders are only read. Running it again rewrites the same files (deterministic).
Requires Pillow and NumPy only.
"""
import csv
import hashlib
import json
import os
import platform
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))  # v1 modules live in the project root

import numpy as np
import PIL
from PIL import Image

import preview_preprocessing_v1 as preview

SIZE = 512
EXPECTED_ROWS = 2453
EXPECTED_COUNTS = [1257, 236, 646, 124, 190]  # training split per grade, as in dataset_v1.CLASS_COUNTS
SPLIT_CSV = Path('environment/data_audit/split_v1/train_v1.csv')
V1_MANIFEST = Path('environment/data_audit/preprocessing_v1/preprocessing_manifest_v1.csv')
OUT_DIR = Path('environment/synthesis_v2')
FIELDS = ['id_code', 'diagnosis', 'original_width', 'original_height', 'crop_left', 'crop_top', 'crop_right',
          'crop_bottom', 'square_side', 'padding_left', 'padding_top', 'padding_right', 'padding_bottom',
          'output_path', 'output_width', 'output_height', 'output_sha256', 'v1_384_identical']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def load_rows(root):
    rows = read_csv(root / SPLIT_CSV)
    require(len(rows) == EXPECTED_ROWS, f'{SPLIT_CSV}: expected {EXPECTED_ROWS} rows, found {len(rows)}')
    require(all(r['split'] == 'train' and r['status'] == 'keep' for r in rows), 'Training manifest has other splits or excluded rows.')
    counts = Counter(int(r['diagnosis']) for r in rows)
    require([counts[g] for g in range(5)] == EXPECTED_COUNTS, f'Training counts per grade differ: {dict(counts)}')
    v1 = {r['id_code']: r for r in read_csv(root / V1_MANIFEST)}
    require(all(r['id_code'] in v1 and v1[r['id_code']]['split'] == 'train' and v1[r['id_code']]['status'] == 'ok'
                for r in rows), 'v1 preprocessing manifest does not cover every training image with status ok.')
    return sorted(rows, key=lambda r: r['id_code']), v1


def square_of(rgb, box):
    """The v1 square: the crop centred on a black canvas (preview_preprocessing_v1.preprocess)."""
    crop = rgb.crop(box)
    side = max(crop.size)
    square = Image.new('RGB', (side, side), 'black')
    square.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
    return square, crop.size


def process_one(row, v1_row, root, out_images):
    image_id = row['id_code']
    with Image.open(root / 'train_images' / (image_id + '.png')) as image:
        image.load()
        width, height = image.size
        require((width, height) == (int(row['width']), int(row['height'])), f'{image_id}: original size differs from the audited record.')
        v1_384, box, warning = preview.preprocess(image)  # the exact v1 function
        rgb = image.convert('RGB')
    require(warning == '', f'{image_id}: the v1 fallback was used ({warning}); v1 had none, so stop and check.')
    recorded = tuple(int(v1_row[k]) for k in ('crop_left', 'crop_top', 'crop_right', 'crop_bottom'))
    require(tuple(box) == recorded, f'{image_id}: crop box {box} differs from the v1 manifest {recorded}.')
    square, (crop_w, crop_h) = square_of(rgb, box)
    require(square.resize((preview.SIZE, preview.SIZE), Image.Resampling.LANCZOS).tobytes() == v1_384.tobytes(),
            f'{image_id}: the rebuilt square does not give the v1 384 image.')
    stored_path = root / 'processed_images_384_v1' / (image_id + '.png')
    require(file_sha(stored_path) == v1_row['output_sha256'], f'{image_id}: stored 384 PNG differs from the v1 manifest hash.')
    with Image.open(stored_path) as stored:
        stored.load()
        require(stored.mode == 'RGB' and stored.tobytes() == v1_384.tobytes(), f'{image_id}: stored 384 PNG differs from the v1 output.')
    output = square.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    destination = out_images / (image_id + '.png')
    temporary = destination.with_suffix('.png.tmp')
    output.save(temporary, format='PNG')
    with Image.open(temporary) as saved:
        saved.load()
        require(saved.mode == 'RGB' and saved.size == (SIZE, SIZE) and saved.tobytes() == output.tobytes(),
                f'{image_id}: saved PNG verification failed.')
    os.replace(temporary, destination)
    side = square.size[0]
    pad_left, pad_top = (side - crop_w) // 2, (side - crop_h) // 2
    return {'id_code': image_id, 'diagnosis': row['diagnosis'], 'original_width': width, 'original_height': height,
            'crop_left': box[0], 'crop_top': box[1], 'crop_right': box[2], 'crop_bottom': box[3], 'square_side': side,
            'padding_left': pad_left, 'padding_top': pad_top, 'padding_right': side - crop_w - pad_left,
            'padding_bottom': side - crop_h - pad_top, 'output_path': destination.relative_to(root).as_posix(),
            'output_width': SIZE, 'output_height': SIZE, 'output_sha256': file_sha(destination), 'v1_384_identical': True}


def write_json(path, data):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def main():
    started = time.perf_counter()
    root = Path.cwd()
    require((root / 'train_images').is_dir() and (root / 'preview_preprocessing_v1.py').is_file(),
            'Run from the project root (C:\\CP2), which holds train_images/ and the v1 files.')
    require(preview.SIZE == 384 and preview.BLACK_THRESHOLD == 7, 'v1 preview settings changed; expected SIZE 384 and threshold 7.')
    rows, v1 = load_rows(root)
    out = root / OUT_DIR
    out_images = out / 'images_512'
    out_images.mkdir(parents=True, exist_ok=True)
    print(f'Preparing {len(rows)} training images at {SIZE} x {SIZE} -> {out_images}', flush=True)
    records = []
    for index, row in enumerate(rows, 1):
        records.append(process_one(row, v1[row['id_code']], root, out_images))
        if index % 100 == 0 or index == len(rows):
            elapsed = time.perf_counter() - started
            eta = elapsed / index * (len(rows) - index)
            print(f'  {index}/{len(rows)} | elapsed {elapsed / 60:.1f} min | ETA {eta / 60:.1f} min', flush=True)
    expected_names = {r['id_code'] + '.png' for r in rows}
    actual_names = {p.name for p in out_images.glob('*.png')}
    require(actual_names == expected_names, 'images_512/ holds files that are not training images, or misses some.')
    manifest = out / 'images_512_manifest.csv'
    with manifest.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    counts = Counter(int(r['diagnosis']) for r in records)
    summary = {
        'version': 'synthesis_images_512_v2', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'COMPLETE', 'images': len(records), 'images_per_grade': [counts[g] for g in range(5)],
        'all_v1_384_identical': all(r['v1_384_identical'] for r in records),
        'settings': {'size': SIZE, 'resize': 'Pillow LANCZOS from the v1 square (crop centred on black)',
                     'crop_box': 'preview_preprocessing_v1.preprocess (threshold 7, margin max(1, round(1% of the longer side)), '
                                 '25% fallback), equal to the v1 preprocessing manifest',
                     'split': 'training only (train_v1.csv); validation and test not read'},
        'sources_sha256': {SPLIT_CSV.as_posix(): file_sha(root / SPLIT_CSV), V1_MANIFEST.as_posix(): file_sha(root / V1_MANIFEST),
                           'preview_preprocessing_v1.py': file_sha(root / 'preview_preprocessing_v1.py'),
                           'v2/synthesis/prepare_512.py': file_sha(Path(__file__))},
        'manifest_sha256': file_sha(manifest),
        'software': {'python': platform.python_version(), 'pillow': PIL.__version__, 'numpy': np.__version__},
        'elapsed_seconds': round(time.perf_counter() - started, 1),
    }
    write_json(out / 'images_512_summary.json', summary)
    print(f'\nPREPARE 512: PASS | {len(records)} images | per grade {summary["images_per_grade"]} | '
          f'all 384 checks identical to v1 | {summary["elapsed_seconds"] / 60:.1f} min')
    print(f'Images: {out_images}\nManifest: {manifest}')
    print('Next: pack for SACF (Git Bash): tar -cf /c/CP2_upload/cp2_synthesis_512.tar -C /c/CP2 environment/synthesis_v2')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, FileNotFoundError, KeyError) as exc:
        print(f'PREPARE 512 STOPPED | {type(exc).__name__}: {exc}', file=sys.stderr)
        sys.exit(1)
