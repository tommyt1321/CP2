r"""Compare two graded grade-check folders image by image (same seeds, same checkpoints).

    ~/envs/cp2/bin/python ~/CP2/v2/synthesis/check_compare.py --new <graded check folder> --reference <graded check folder>

For every checkpoint and grade present in both folders, the ensemble's predictions for the same seeds are paired:
agreement (share predicted as the LoRA's grade) in each folder, McNemar's exact test on the paired images
(two-sided), the share predicted as grade 0, and the decision of the grade-check rule in each folder. The header
shows what differs between the two folders: guidance scale, LoRA runs and their prior-loss weights.
Use: the LoRAs retrained with prior-loss weight 0.1 against job 9394 (weight 1.0), 11 Dec 2026.

Output: check_compare.json in the new folder.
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


def ensemble_predictions(folder):
    """{(step, grade, seed): predicted grade} of the ensemble."""
    with open(folder / 'predictions.csv', encoding='utf-8', newline='') as stream:
        return {(int(r['step']), int(r['grade']), int(r['seed'])): int(r['predicted'])
                for r in csv.DictReader(stream) if r['grader'] == 'ensemble'}


def describe(folder):
    """Guidance scale and, per grade, the LoRA run name and its prior-loss weight."""
    generated = json.loads((folder / 'generate_summary.json').read_text(encoding='utf-8'))
    runs = {}
    for entry in generated.get('runs', []):
        run = Path(entry['run'])
        try:
            weight = json.loads((run / 'run_settings.json').read_text(encoding='utf-8')).get('prior_loss_weight')
        except (OSError, ValueError):
            weight = None
        runs[int(entry['grade'])] = {'run': run.name, 'prior_loss_weight': weight}
    return {'guidance_scale': generated.get('guidance_scale'), 'sampling_steps': generated.get('sampling_steps'),
            'size': generated.get('size'), 'runs': runs}


def rule_results(folder):
    summary = json.loads((folder / 'grade_check_summary.json').read_text(encoding='utf-8'))
    return {(int(step), int(grade)): entry['result'] for step, grades in summary['results'].items()
            for grade, entry in grades.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--new', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    args = parser.parse_args()
    try:
        new_dir, ref_dir = args.new.resolve(), args.reference.resolve()
        for folder in (new_dir, ref_dir):
            for name in ('predictions.csv', 'grade_check_summary.json', 'generate_summary.json'):
                require((folder / name).is_file(), f'{folder}: {name} missing (not a graded check folder).')
        new, ref = ensemble_predictions(new_dir), ensemble_predictions(ref_dir)
        new_rule, ref_rule = rule_results(new_dir), rule_results(ref_dir)
        new_info, ref_info = describe(new_dir), describe(ref_dir)
        pairs = sorted({(s, g) for s, g, _ in new} & {(s, g) for s, g, _ in ref})
        require(pairs, 'No checkpoint and grade in both folders.')
        print(f'Check comparison | reference {ref_dir.name} vs new {new_dir.name} | ensemble, same seeds')
        for label, info in (('reference', ref_info), ('new', new_info)):
            print(f"  {label:9s}: guidance {info['guidance_scale']} | {info['sampling_steps']} sampling steps | "
                  f"{info['size']} px | " + ' | '.join(f"g{g} {r['run']} (prior-loss weight {r['prior_loss_weight']})"
                                                     for g, r in sorted(info['runs'].items())))
        print('step grade images | agreement ref -> new | McNemar lost/gained p | predicted 0 ref -> new | rule ref -> new')
        out = {'reference': str(ref_dir), 'new': str(new_dir), 'reference_settings': ref_info, 'new_settings': new_info,
               'results': {}}
        for step, grade in pairs:
            seeds = sorted(s for st, g, s in new if st == step and g == grade and (st, g, s) in ref)
            a = [ref[(step, grade, s)] == grade for s in seeds]
            b = [new[(step, grade, s)] == grade for s in seeds]
            lost = sum(x and not y for x, y in zip(a, b))
            gained = sum(y and not x for x, y in zip(a, b))
            p = gc.mcnemar_exact(lost, gained)
            entry = {'images': len(seeds), 'agreement_reference': sum(a) / len(seeds), 'agreement_new': sum(b) / len(seeds),
                     'mcnemar_lost_gained': [lost, gained], 'mcnemar_p': p,
                     'predicted_0_reference': sum(ref[(step, grade, s)] == 0 for s in seeds) / len(seeds),
                     'predicted_0_new': sum(new[(step, grade, s)] == 0 for s in seeds) / len(seeds),
                     'rule_reference': ref_rule.get((step, grade)), 'rule_new': new_rule.get((step, grade))}
            out['results'].setdefault(str(step), {})[str(grade)] = entry
            print(f"{step:5d}  {grade}    {len(seeds):4d}  |  {entry['agreement_reference']:.3f} -> {entry['agreement_new']:.3f}     | "
                  f"{lost:3d}/{gained:<3d} {gc.pvalue(p):>6}        | {entry['predicted_0_reference']:.2f} -> "
                  f"{entry['predicted_0_new']:.2f}           | {entry['rule_reference']} -> {entry['rule_new']}")
        (new_dir / 'check_compare.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
        print(f'CHECK COMPARISON DONE | {new_dir / "check_compare.json"}')
        return 0
    except Exception as exc:
        print(f'CHECK COMPARISON STOPPED | {type(exc).__name__}: {exc}')
        return 1


if __name__ == '__main__':
    sys.exit(main())
