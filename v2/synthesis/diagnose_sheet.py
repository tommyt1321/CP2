r"""Diagnosis, part 4: two contact sheets for a visual check (small JPG files to download).

    python ~/CP2/v2/synthesis/diagnose_sheet.py --vae <vae folder> --new <graded check folder> --reference <graded check folder> --step 1000 --out <folder>

sheet_vae.jpg: per grade 1-4, two validation images that the ensemble grades correctly in the resampled version:
the resampled image, the autoencoded image, and both enlarged 2x around the 128 x 128 window where the two differ
most (black canvas excluded), with the ensemble's predicted grade.
sheet_guidance.jpg: per grade, the first four seeds at the reference and at the new guidance scale, with the
ensemble's predicted grade.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TILE, LABEL = 256, 22


def font(size=15):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def tile(image, text, size=TILE):
    canvas = Image.new('RGB', (size, size + LABEL), 'white')
    canvas.paste(image.convert('RGB').resize((size, size), Image.Resampling.LANCZOS), (0, LABEL))
    ImageDraw.Draw(canvas).text((4, 3), text, fill='black', font=font())
    return canvas


def grid(tiles, columns):
    rows = [tiles[i:i + columns] for i in range(0, len(tiles), columns)]
    w, h = tiles[0].size
    sheet = Image.new('RGB', (w * columns, h * len(rows)), 'white')
    for r, row in enumerate(rows):
        for c, t in enumerate(row):
            sheet.paste(t, (c * w, r * h))
    return sheet


def worst_window(a, b, window=128, stride=16):
    """Top-left corner of the window where the two images differ most, ignoring the black canvas."""
    diff = np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(2)
    inside = a.max(2) > 20
    best, corner = -1., (0, 0)
    for y in range(0, a.shape[0] - window + 1, stride):
        for x in range(0, a.shape[1] - window + 1, stride):
            if inside[y:y + window, x:x + window].mean() < 0.9:
                continue
            value = float(diff[y:y + window, x:x + window].mean())
            if value > best:
                best, corner = value, (y, x)
    return corner


def ensemble(path, key_fields, step=None):
    out = {}
    with open(path, encoding='utf-8', newline='') as stream:
        for r in csv.DictReader(stream):
            if r['grader'] != 'ensemble' or (step is not None and int(r['step']) != step):
                continue
            out[tuple(r[k] for k in key_fields)] = int(r['predicted'])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--vae', type=Path)
    parser.add_argument('--new', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--step', type=int, default=1000)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--per-grade', type=int, default=2)
    args = parser.parse_args()
    try:
        args.out.mkdir(parents=True, exist_ok=True)
        if args.vae:
            images = list(csv.DictReader(open(args.vae / 'vae_images.csv', encoding='utf-8', newline='')))
            pred = ensemble(args.vae / 'vae_predictions.csv', ('id_code', 'version'))
            tiles = []
            for g in (1, 2, 3, 4):
                rows = [r for r in images if int(r['diagnosis']) == g]
                right = [r for r in rows if pred.get((r['id_code'], 'resampled')) == g]
                for r in (right + [r for r in rows if r not in right])[:args.per_grade]:
                    a = np.asarray(Image.open(args.vae / r['resampled_file']).convert('RGB'))
                    b = np.asarray(Image.open(args.vae / r['vae_file']).convert('RGB'))
                    y, x = worst_window(a, b)
                    pa, pb = pred.get((r['id_code'], 'resampled')), pred.get((r['id_code'], 'vae'))
                    tiles += [tile(Image.fromarray(a), f"g{g} {r['id_code'][:8]} resampled -> pred {pa}"),
                              tile(Image.fromarray(b), f'autoencoded -> pred {pb}'),
                              tile(Image.fromarray(a[y:y + 128, x:x + 128]), f'resampled 2x (y{y} x{x})'),
                              tile(Image.fromarray(b[y:y + 128, x:x + 128]), 'autoencoded 2x')]
            if tiles:
                grid(tiles, 4).save(args.out / 'sheet_vae.jpg', quality=88)
                print(f'Saved {args.out / "sheet_vae.jpg"}')
        if args.new and args.reference:
            new = ensemble(args.new / 'predictions.csv', ('grade', 'seed'), args.step)
            ref = ensemble(args.reference / 'predictions.csv', ('grade', 'seed'), args.step)
            g_new = json.loads((args.new / 'generate_summary.json').read_text(encoding='utf-8'))['guidance_scale']
            g_ref = json.loads((args.reference / 'generate_summary.json').read_text(encoding='utf-8'))['guidance_scale']
            tiles = []
            grades = sorted({int(g) for g, _ in new} & {int(g) for g, _ in ref})
            for g in grades:
                seeds = sorted(int(s) for gg, s in new if int(gg) == g)[:4]
                for folder, guidance, table in ((args.reference, g_ref, ref), (args.new, g_new, new)):
                    for s in seeds:
                        path = folder / f'g{g}_s{args.step:05d}' / f'seed_{s}.png'
                        tiles.append(tile(Image.open(path), f'g{g} guid {guidance:g} s{s} -> pred {table.get((str(g), str(s)))}', 192))
            if tiles:
                grid(tiles, 2 * min(4, len(tiles) // (2 * len(grades)))).save(args.out / 'sheet_guidance.jpg', quality=88)
                print(f'Saved {args.out / "sheet_guidance.jpg"}')
        return 0
    except Exception as exc:
        print(f'SHEET STOPPED | {type(exc).__name__}: {exc}')
        return 1


if __name__ == '__main__':
    sys.exit(main())
