r"""Numbered contact sheets of the kept images of a filter run, for the visual review before training.

    ~/envs/cp2/bin/python ~/CP2/v2/synthesis/review_sheets.py --final environment/synthesis_v2/final/final_<job> \
        --counts 1=240,3=192,4=333 --out environment/synthesis_v2/review/review_<job>

Reads pool_decisions.csv and final_summary.json of a final_filter.py run and shows, per grade, the first N kept images
in the order the manifests use them (pools in the given order, then seed), prepared exactly as the filter prepared
them (384 x 384, with the background mask if the run used it). Each tile is labelled with its number within the grade
and its seed; "U" marks images that are in a manifest of that run. Sheets: review_g<grade>_<k>.jpg, 48 tiles each
(8 x 6, 192 px). review_index.csv maps every number to its id_code, pool and seed, so marked numbers can be turned
into an exclusion list for final_filter.py --exclude. Reads and writes nothing else.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import final_filter as ff

require = ff.require
PER_SHEET = 48


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--final', type=Path, required=True, help='a final_filter.py output folder')
    parser.add_argument('--counts', required=True, help='grade=N,... first N kept images per grade')
    parser.add_argument('--out', type=Path, required=True, help='new folder')
    parser.add_argument('--root', type=Path, default=ff.gc.PROJECT_ROOT)
    args = parser.parse_args()
    try:
        root = args.root.resolve()
        final = (args.final if args.final.is_absolute() else root / args.final).resolve()
        out = (args.out if args.out.is_absolute() else root / args.out).resolve()
        counts = {}
        for part in args.counts.split(','):
            g, n = part.split('=')
            require(int(g) in range(5) and int(n) > 0, f'Invalid count: {part}')
            counts[int(g)] = int(n)
        summary = json.loads((final / 'final_summary.json').read_text(encoding='utf-8'))
        masked = summary['rules'].get('background_mask', 'none') != 'none'
        order, files = {}, {}
        for k, info in enumerate(summary['pools']):
            pool = Path(info['pool'])
            order[pool.name] = k
            with open(pool / 'generated.csv', encoding='utf-8', newline='') as stream:
                for r in csv.DictReader(stream):
                    files[(pool.name, int(r['seed']))] = pool / r['file']
        with open(final / 'pool_decisions.csv', encoding='utf-8', newline='') as stream:
            decisions = [r for r in csv.DictReader(stream) if r['kept'] == 'True']
        decisions.sort(key=lambda r: (order[r['pool']], int(r['seed'])))
        out.mkdir(parents=True, exist_ok=False)
        index = []
        for g, n in sorted(counts.items()):
            rows = [r for r in decisions if int(r['grade']) == g][:n]
            require(rows, f'No kept images of grade {g}.')
            entries = []
            for number, r in enumerate(rows, start=1):
                path = files[(r['pool'], int(r['seed']))]
                used = r['used'] == 'True'
                entries.append((ff.prepare(path, masked), f"#{number:03d} s{r['seed']}{' U' if used else ''}"))
                index.append({'grade': g, 'number': number, 'id_code': r['id_code'], 'pool': r['pool'], 'seed': r['seed'],
                              'used': used, 'predicted': r['predicted'], 'ensemble_probability': r['ensemble_probability']})
            for k in range(0, len(entries), PER_SHEET):
                ff.sheet(entries[k:k + PER_SHEET], out / f'review_g{g}_{k // PER_SHEET + 1:02d}.jpg', columns=8, tile=192)
            print(f'Grade {g}: {len(rows)} kept images (of {sum(int(r["grade"]) == g for r in decisions)}), '
                  f'{sum(x["used"] for x in index if x["grade"] == g)} of them in a manifest, '
                  f'{(len(rows) + PER_SHEET - 1) // PER_SHEET} sheets', flush=True)
        with open(out / 'review_index.csv', 'w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(index[0]))
            writer.writeheader()
            writer.writerows(index)
        print(f'REVIEW SHEETS DONE | {out} | background mask: {masked}', flush=True)
        return 0
    except Exception as exc:
        print(f'REVIEW SHEETS STOPPED | {type(exc).__name__}: {exc}', flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
