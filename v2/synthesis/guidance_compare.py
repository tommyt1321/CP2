r"""Diagnosis, part 3: the same LoRA checkpoint and seeds at two guidance scales, compared image by image.

    ~/envs/cp2/bin/python ~/CP2/v2/synthesis/guidance_compare.py --new <graded check folder> --reference <graded check folder> --step 1000

Both folders are graded by grade_check_classify.py (the new one at a higher guidance scale, the reference at 7.5:
job 9394). For every grade present in both at the given checkpoint, the ensemble's results for the same seeds are
paired: agreement (share predicted as the LoRA's grade) at each guidance scale, McNemar's exact test on the paired
images (two-sided), the share predicted as grade 0, and the decision of the grade check rule in each folder.
Next step by outcome, fixed with the grade-check rule on 10 Dec 2026: a grade that reaches PASS
at the higher scale uses it; a WEAK grade can only be used with the per-image filter; FAIL stays unused.

Output: guidance_compare.json in the new folder.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import grade_check_classify as gc

require = gc.require


def ensemble_rows(folder, step):
    """{(grade, seed): predicted grade} of the ensemble at one checkpoint, and the folder's guidance scale."""
    with open(folder / 'predictions.csv', encoding='utf-8', newline='') as stream:
        rows = {(int(r['grade']), int(r['seed'])): int(r['predicted']) for r in csv.DictReader(stream)
                if r['grader'] == 'ensemble' and int(r['step']) == step}
    generated = json.loads((folder / 'generate_summary.json').read_text(encoding='utf-8'))
    return rows, generated


def decisions(folder, step):
    """{grade: PASS / WEAK / FAIL} of the grade check rule at one checkpoint, from grade_check_summary.json."""
    summary = json.loads((folder / 'grade_check_summary.json').read_text(encoding='utf-8'))
    per_step = summary['results'].get(str(step), {})
    return {int(g): v['result'] for g, v in per_step.items()}


def guidance_of(generated):
    for key in ('guidance', 'guidance_scale'):
        if key in generated:
            return generated[key]
        if key in generated.get('settings', {}):
            return generated['settings'][key]
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--new', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--step', type=int, default=1000)
    args = parser.parse_args()
    try:
        new_dir, ref_dir = args.new.resolve(), args.reference.resolve()
        for folder in (new_dir, ref_dir):
            require((folder / 'predictions.csv').is_file() and (folder / 'grade_check_summary.json').is_file(),
                    f'{folder}: not a graded check folder.')
        new, new_gen = ensemble_rows(new_dir, args.step)
        ref, ref_gen = ensemble_rows(ref_dir, args.step)
        new_cat, ref_cat = decisions(new_dir, args.step), decisions(ref_dir, args.step)
        g_new, g_ref = guidance_of(new_gen), guidance_of(ref_gen)
        grades = sorted({g for g, _ in new} & {g for g, _ in ref})
        require(grades, f'No grade at checkpoint {args.step} in both folders.')
        print(f'Guidance comparison | checkpoint {args.step} | guidance {g_ref} (reference) vs {g_new} (new) | ensemble, same seeds')
        print('grade images | agreement ref -> new | McNemar lost/gained p | predicted 0 ref -> new | rule ref -> new')
        out = {'step': args.step, 'reference': str(ref_dir), 'new': str(new_dir), 'guidance_reference': g_ref,
               'guidance_new': g_new, 'grades': {}}
        for g in grades:
            seeds = sorted(s for gg, s in new if gg == g and (g, s) in ref)
            require(seeds, f'grade {g}: no common seeds.')
            a = [ref[(g, s)] == g for s in seeds]
            b = [new[(g, s)] == g for s in seeds]
            lost = sum(x and not y for x, y in zip(a, b))
            gained = sum(y and not x for x, y in zip(a, b))
            p = gc.mcnemar_exact(lost, gained)
            zero_ref = sum(ref[(g, s)] == 0 for s in seeds) / len(seeds)
            zero_new = sum(new[(g, s)] == 0 for s in seeds) / len(seeds)
            entry = {'images': len(seeds), 'agreement_reference': sum(a) / len(seeds), 'agreement_new': sum(b) / len(seeds),
                     'mcnemar_lost_gained': [lost, gained], 'mcnemar_p': p, 'predicted_0_reference': zero_ref,
                     'predicted_0_new': zero_new, 'rule_reference': ref_cat.get(g), 'rule_new': new_cat.get(g)}
            out['grades'][str(g)] = entry
            print(f"  {g}    {len(seeds):4d}  |  {entry['agreement_reference']:.3f} -> {entry['agreement_new']:.3f}     | "
                  f"{lost:3d}/{gained:<3d} {gc.pvalue(p):>6}        | {zero_ref:.2f} -> {zero_new:.2f}           | "
                  f"{entry['rule_reference']} -> {entry['rule_new']}")
        (new_dir / 'guidance_compare.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
        print(f'GUIDANCE COMPARISON DONE | {new_dir / "guidance_compare.json"}')
        return 0
    except Exception as exc:
        print(f'GUIDANCE COMPARISON STOPPED | {type(exc).__name__}: {exc}')
        return 1


if __name__ == '__main__':
    sys.exit(main())
