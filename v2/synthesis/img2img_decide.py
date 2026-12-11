r"""Img2img grade check, part 3: choose the strength for a grade and size its pool.

    ~/envs/cp2/bin/python ~/CP2/v2/synthesis/img2img_decide.py --check <check folder> [--grade 1] [--amounts 2a=236,2b=410]

Reads a check folder written by img2img_generate.py (check mode) and graded by grade_check_classify.py. For every
grade and strength it shows the grade-check result (rule of 10 Dec 2026, on the ensemble; the step column there is
strength x 1000) and the share of images that would pass each check of final_filter.py:
  grade   the ensemble predicts the image's grade;
  copy    the cosine to the nearest training image of the grade is not above the grade's real-real median;
  border  the corner non-black share of the 384 x 384 image is not above the 99th percentile of the real training
          images;
  usable  all three, i.e. the share of a pool that final_filter.py would keep.

Strength rule for --grade (fixed 11 Dec 2026, before any img2img result):
  1. Eligible: strengths with result PASS that are not HIGH (agreement significantly above the real validation
     recall; the 10 Dec rule reads this as a sign of copied training images, which img2img at a low strength is
     expected to produce, since the classifiers were trained on the source images). If no strength is eligible,
     the WEAK strengths that are not HIGH; if none, the grade fails.
  2. Among the eligible strengths, the highest usable share (a tie goes to the higher strength, the larger change).
  3. Pool size per amount: needed / usable share x 1.2 (the margin used for the grade 3 and 4 pools), rounded up;
     time from the check's seconds per image at that strength.

Outputs in the check folder: img2img_images.csv (every image with its checks), img2img_sheet.jpg (source and the
image at every strength: 8 sources of --grade, 2 of each other grade), img2img_decision.json.
"""
import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np
from PIL import Image

import final_filter as ff

gc, d, require = ff.gc, ff.d, ff.require
MARGIN = 1.2


def parse_amounts(text):
    amounts = {}
    for part in text.split(','):
        name, count = part.split('=')
        require(name and int(count) > 0, f'Invalid amount: {part}')
        amounts[name] = int(count)
    return amounts


def choose(strengths, results, usable):
    """(strength, level) by the rule above, or (None, 'FAIL')."""
    for level in ('PASS', 'WEAK'):
        eligible = [s for s in strengths if results[s]['result'] == level and not results[s]['significantly_above_real_recall']]
        if eligible:
            return max(eligible, key=lambda s: (usable[s], s)), level
    return None, 'FAIL'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', type=Path, required=True)
    parser.add_argument('--grade', type=int, default=1, help='grade to decide for (default 1)')
    parser.add_argument('--amounts', default='2a=236,2b=410', help='images needed per amount for --grade')
    parser.add_argument('--root', type=Path, default=gc.PROJECT_ROOT)
    args = parser.parse_args()
    started = time.perf_counter()
    try:
        check, root = args.check.resolve(), args.root.resolve()
        generated = json.loads((check / 'generate_summary.json').read_text(encoding='utf-8'))
        require(generated.get('kind') == 'img2img' and generated.get('mode') == 'check', f'{check}: not an img2img check.')
        graded = json.loads((check / 'grade_check_summary.json').read_text(encoding='utf-8'))
        require(graded.get('status') == 'COMPLETE', f'{check}: grading not complete.')
        amounts = parse_amounts(args.amounts)
        grader = graded['tests_on']
        with open(check / 'generated.csv', encoding='utf-8', newline='') as stream:
            images = list(csv.DictReader(stream))
        with open(check / 'predictions.csv', encoding='utf-8', newline='') as stream:
            predicted = {r['image_id']: int(r['predicted']) for r in csv.DictReader(stream) if r['grader'] == grader}
        require(len(predicted) == len(images), 'predictions.csv does not cover generated.csv.')
        copy_threshold = {int(r['grade']): float(r['real_real_nearest_reference']['p50']) for r in generated['runs']}
        steps = sorted({int(r['step']) for r in images})
        grades = sorted({int(r['grade']) for r in images})
        require(args.grade in grades, f'No images of grade {args.grade} in the check.')

        # border threshold from the real training images, as in final_filter.py
        project = d.load_project(root)
        mask = ff.corner_mask(d.SIZE)
        real_shares = []
        for r in project['rows']['train']:
            with Image.open(root / 'processed_images_384_v1' / f"{r['id_code']}.png") as image:
                real_shares.append(ff.corner_share(np.asarray(image.convert('RGB')), mask))
        border_threshold = float(np.percentile(real_shares, ff.BORDER_PERCENTILE))

        for r in images:
            with Image.open(check / r['file']) as image:
                small = image.convert('RGB').resize((d.SIZE, d.SIZE), Image.Resampling.LANCZOS)
            g = int(r['grade'])
            r['predicted'] = predicted[r['image_id']]
            r['grade_ok'] = r['predicted'] == g
            r['copy_ok'] = float(r['max_cosine']) <= copy_threshold[g]
            r['corner_nonblack_share'] = ff.corner_share(np.asarray(small), mask)
            r['border_ok'] = r['corner_nonblack_share'] <= border_threshold
            r['usable'] = r['grade_ok'] and r['copy_ok'] and r['border_ok']

        table, seconds = {}, {}
        for x in generated['sets']:
            seconds[(int(x['grade']), int(x['step']))] = float(x['seconds_per_image'])
        print(f'Img2img strength check | grader {grader} | checkpoint {generated["checkpoint"]} | border threshold '
              f'{border_threshold:.4f} ({len(real_shares)} real training images)')
        print('grade strength  result      agree  control | grade-ok  copy-ok  border-ok  usable | source cos  s/image')
        for g in grades:
            table[g] = {}
            for s in steps:
                rows = [r for r in images if int(r['grade']) == g and int(r['step']) == s]
                res = graded['results'][str(s)][str(g)]
                x = graded['synthetic'][grader][str(s)]['grades'][str(g)]
                share = {k: float(np.mean([r[k] for r in rows])) for k in ('grade_ok', 'copy_ok', 'border_ok', 'usable')}
                table[g][s] = {'strength': s / 1000, 'images': len(rows), 'result': res['result'],
                               'significantly_above_real_recall': res['significantly_above_real_recall'],
                               'agreement': x['agreement'], 'control': x['control'], **share,
                               'source_cosine_mean': float(np.mean([float(r['source_cosine']) for r in rows])),
                               'seconds_per_image': seconds.get((g, s))}
                t = table[g][s]
                flag = res['result'] + ('+HIGH' if res['significantly_above_real_recall'] else '')
                print(f'  {g}    {s / 1000:.2f}    {flag:<10} {t["agreement"]:.3f}  {t["control"]:.3f}  |  {t["grade_ok"]:.3f}    '
                      f'{t["copy_ok"]:.3f}    {t["border_ok"]:.3f}    {t["usable"]:.3f} |   {t["source_cosine_mean"]:.4f}    '
                      f'{t["seconds_per_image"] if t["seconds_per_image"] is not None else float("nan"):.2f}')

        g = args.grade
        strength, level = choose(steps, {s: table[g][s] for s in steps}, {s: table[g][s]['usable'] for s in steps})
        decision = {'grade': g, 'result': level, 'strength': strength / 1000 if strength else None,
                    'checkpoint': generated['checkpoint'], 'pools': {}}
        if strength is None:
            print(f'\nDecision, grade {g}: FAIL - no strength is PASS or WEAK without HIGH. Exp 2 goes on without '
                  f'grade {g} images (limitation).')
        else:
            usable = table[g][strength]['usable']
            spi = table[g][strength]['seconds_per_image']
            print(f'\nDecision, grade {g}: strength {strength / 1000:.2f} ({level}), usable share {usable:.3f}')
            if usable == 0:
                print('  No image of this strength passed all three filters; a pool cannot be sized.')
            else:
                for name, n in amounts.items():
                    pool = math.ceil(n / usable * MARGIN)
                    decision['pools'][name] = {'needed': n, 'pool_images': pool,
                                               'hours_at_check_speed': round(pool * spi / 3600, 2) if spi else None}
                    print(f'  amount {name}: {n} images -> pool of {pool} images'
                          + (f' (about {pool * spi / 3600:.1f} h of generation at the check speed)' if spi else ''))

        with open(check / 'img2img_images.csv', 'w', encoding='utf-8', newline='') as stream:
            fields = ['image_id', 'grade', 'strength', 'seed', 'source_id', 'predicted', 'max_cosine', 'source_cosine',
                      'corner_nonblack_share', 'grade_ok', 'copy_ok', 'border_ok', 'usable']
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for r in images:
                writer.writerow({k: r[k] for k in fields})

        # the sheet: one row per source, the source image first, then the image at every strength
        settings = {int(x['grade']): json.loads((Path(x['run']) / 'run_settings.json').read_text(encoding='utf-8'))
                    for x in generated['runs']}
        entries = []
        for grade in grades:
            rows = [r for r in images if int(r['grade']) == grade]
            for source in list(dict.fromkeys(r['source_id'] for r in rows))[:8 if grade == g else 2]:
                entries.append((Image.open(Path(settings[grade]['images_dir']) / f'{source}.png'), f'g{grade} source {source[:8]}'))
                for s in steps:
                    r = next(x for x in rows if x['source_id'] == source and int(x['step']) == s)
                    marks = ''.join(m for m, ok in (('G', r['grade_ok']), ('C', r['copy_ok']), ('B', r['border_ok'])) if not ok)
                    entries.append((Image.open(check / r['file']),
                                    f'{s / 1000:.2f} p{r["predicted"]} cos {float(r["max_cosine"]):.3f} {marks or "ok"}'))
        ff.sheet(entries, check / 'img2img_sheet.jpg', columns=1 + len(steps))

        summary = {'created_utc': datetime.now(timezone.utc).isoformat(), 'status': 'DONE', 'check': str(check),
                   'grader': grader, 'border_threshold': border_threshold, 'copy_threshold': copy_threshold,
                   'table': {str(k): {str(s): v for s, v in t.items()} for k, t in table.items()},
                   'decision': decision, 'margin': MARGIN,
                   'rule': 'eligible: PASS and not HIGH (else WEAK and not HIGH); among them the highest usable share, '
                           'a tie to the higher strength; fixed 11 Dec 2026 before any img2img result',
                   'code_sha256': {Path(__file__).name: d.sha256(Path(__file__))},
                   'seconds': round(time.perf_counter() - started, 1)}
        (check / 'img2img_decision.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print(f'IMG2IMG DECISION DONE | {check}', flush=True)
        return 0
    except Exception as exc:
        print(f'IMG2IMG DECISION STOPPED | {type(exc).__name__}: {exc}', flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
