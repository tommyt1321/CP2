r"""Contact sheets of graded grade-check images, grouped by the ensemble's predicted grade (visual check).

    ~/envs/cp2/bin/python ~/CP2/v2/synthesis/check_sheet.py --check <graded check folder> --panel 4:1500:4,0 [--panel ...] --out <folder>

A panel "grade:step:p1,p2,..." gives one sheet for that LoRA grade and checkpoint: the first row shows real
validation images of the same grade (the first --per-row by image ID), then one row per listed predicted grade with
the first --per-row images (by seed) that the ensemble assigned to it. Each tile is labelled with the seed, the
predicted grade and the ensemble's probability of the LoRA grade. Only reads files; writes sheet_g<grade>_s<step>.jpg.
"""
import argparse
import csv
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent
TILE, LABEL = 256, 22


def font(size=15):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def tile(image, text):
    canvas = Image.new('RGB', (TILE, TILE + LABEL), 'white')
    if image is not None:
        canvas.paste(image.convert('RGB').resize((TILE, TILE), Image.Resampling.LANCZOS), (0, LABEL))
    ImageDraw.Draw(canvas).text((4, 3), text, fill='black', font=font())
    return canvas


def parse_panel(text):
    grade, step, preds = text.split(':')
    return int(grade), int(step), [int(p) for p in preds.split(',')]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', type=Path, required=True, help='graded check folder (with predictions.csv)')
    parser.add_argument('--panel', action='append', required=True, help='grade:step:predicted,predicted,...')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--per-row', type=int, default=8)
    parser.add_argument('--root', type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()
    try:
        check = args.check.resolve()
        if not (check / 'predictions.csv').is_file():
            raise ValueError(f'{check}: no predictions.csv (not graded).')
        panels = [parse_panel(p) for p in args.panel]
        ensemble = {}
        with open(check / 'predictions.csv', encoding='utf-8', newline='') as stream:
            for r in csv.DictReader(stream):
                if r['grader'] == 'ensemble':
                    ensemble[(int(r['grade']), int(r['step']), int(r['seed']))] = (int(r['predicted']),
                                                                                [float(r[f'p{k}']) for k in range(5)])
        with open(args.root / 'environment/data_audit/split_v1/validation_v1.csv', encoding='utf-8', newline='') as stream:
            validation = sorted((r['id_code'], int(r['diagnosis'])) for r in csv.DictReader(stream))
        args.out.mkdir(parents=True, exist_ok=True)
        for grade, step, preds in panels:
            folder = check / f'g{grade}_s{step:05d}'
            if not folder.is_dir():
                raise ValueError(f'{folder} not found.')
            rows = []
            real = [i for i, g in validation if g == grade][:args.per_row]
            rows.append([tile(Image.open(args.root / 'processed_images_384_v1' / f'{i}.png'), f'REAL grade {grade} {i[:8]}')
                         for i in real])
            for p in preds:
                seeds = sorted(s for (g, st, s), (q, _) in ensemble.items() if g == grade and st == step and q == p)
                row = []
                for s in seeds[:args.per_row]:
                    prob = ensemble[(grade, step, s)][1][grade]
                    row.append(tile(Image.open(folder / f'seed_{s}.png'), f'g{grade} s{step} seed {s} -> {p} (p{grade} {prob:.2f})'))
                if not row:
                    row = [tile(None, f'no image predicted {p}')]
                rows.append(row)
                print(f'grade {grade} step {step}: {len(seeds)} images predicted {p}; showing {len(row)}')
            width = max(len(r) for r in rows) * TILE
            sheet = Image.new('RGB', (width, len(rows) * (TILE + LABEL)), 'white')
            for k, row in enumerate(rows):
                for c, t in enumerate(row):
                    sheet.paste(t, (c * TILE, k * (TILE + LABEL)))
            path = args.out / f'sheet_g{grade}_s{step}.jpg'
            sheet.save(path, quality=90)
            print(f'Saved {path}')
        print(f'SHEETS DONE | {args.out}')
        return 0
    except Exception as exc:
        print(f'SHEETS STOPPED | {type(exc).__name__}: {exc}')
        return 1


if __name__ == '__main__':
    sys.exit(main())
