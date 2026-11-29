"""Is the adapter's gain a uniform shift, or a per-category rewrite?

The project's central claim is that an adapter REWRITES the model's output edge:
it moves the boundary for particular categories rather than raising accuracy
everywhere by the same amount.  That claim is falsifiable, and this tool falsifies
it or confirms it on any corpus that labels its questions by category.

The test
--------
If the adapter merely added a constant advantage, every category would gain the
same and the spread across categories would be zero.  If it rewrote a boundary,
the gain would differ across categories.  The sharper version of the claim says
the gain should be LARGEST where the frozen base is weakest -- that is what
"rewriting the edge" means, as opposed to "shifting everything".

The null is therefore explicit: a spread of 0.0 pp and no correlation with the
base's weakness.

What this does NOT do
---------------------
It does not fit anything on labels.  The category labels are read from the
manifest, and the accuracy of each arm is read from the predictions that were
already written.  Nothing is learned and nothing is selected.

Run from the repository root:

    python3 -I research/tools/category_shift.py --run <folder> [--manifest <jsonl>]
        [--arms <a> <b> ...] [--min-rows 100]

`<folder>` is a scoring folder (one with `runs/<arm>/mcq/predictions.jsonl`).
The manifest is looked for at `<folder>/../holdout/holdout.jsonl` by default.
"""
import argparse
import json
import pathlib
from collections import defaultdict


def read_jsonl(path):
    with open(path) as handle:
        return [json.loads(line) for line in handle]


def base_id(row_id):
    """The manifest id, without the option-order suffix the scoring rows carry."""
    return row_id.rsplit('#', 1)[0] if '#' in row_id else row_id


def label_of(row, manifest, field):
    """The category label of a row.

    Two corpora label their rows differently: the held-out AVQA manifest carries a
    `question_type` per question, while MMAU's scoring rows carry `category` and `domain`
    directly on the row (and `category` there is a list).  Both are handled.
    """
    if field == 'question_type':
        return manifest.get(base_id(row['id']), {}).get('question_type')
    value = row.get(field)
    if isinstance(value, list):
        return '|'.join(sorted(str(v) for v in value))
    return None if value is None else str(value)


def per_category(folder, arm, manifest, mcq_rows, field):
    """Accuracy per question category, and the row count of each."""
    hits, counts = defaultdict(int), defaultdict(int)
    path = pathlib.Path(folder) / 'runs' / arm / 'mcq' / 'predictions.jsonl'
    for row, given in zip(mcq_rows, read_jsonl(path)):
        category = label_of(row, manifest, field)
        if category is None:
            continue
        counts[category] += 1
        # Every option whose TEXT equals the gold text is acceptable, not just the first one.
        # 92 of the 12,004 held-out rows have a duplicated option, and in 48 of them the
        # duplicated one IS the gold.  `choices.index(gold_text)` would take only the first
        # match and score a correct answer to the duplicate as wrong; the project's own
        # scoring code (`experiments/ms_swift_aqa/evaluate.py::correct_letters`) accepts all
        # of them, and it stores them in the predictions as `correct_letters`.  Reading that
        # field keeps the two in step.
        accepted = given.get('correct_letters')
        if not accepted:
            accepted = [chr(ord('A') + k) for k, text in enumerate(row['choices'])
                        if text == row['gold_text']]
        hits[category] += (given['prediction'].strip() in accepted)
    return ({c: 100.0 * hits[c] / n for c, n in counts.items()}, dict(counts))


def spearman(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    rx = {i: r for r, i in enumerate(sorted(range(n), key=lambda i: xs[i]))}
    ry = {i: r for r, i in enumerate(sorted(range(n), key=lambda i: ys[i]))}
    d2 = sum((rx[i] - ry[i]) ** 2 for i in range(n))
    return 1 - 6 * d2 / (n * (n * n - 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=pathlib.Path, required=True)
    parser.add_argument('--manifest', type=pathlib.Path)
    parser.add_argument('--arms', nargs='*')
    parser.add_argument('--min-rows', type=int, default=100)
    parser.add_argument('--base-arm', default='frozen-base')
    parser.add_argument('--field', default='question_type',
                        help="the category field: 'question_type' (AVQA manifest), 'category' or "
                             "'domain' (on the MMAU rows themselves)")
    args = parser.parse_args()

    folder = args.run
    manifest_path = args.manifest
    if manifest_path is None:
        candidate = folder.parent / 'holdout' / 'holdout.jsonl'
        manifest_path = candidate if candidate.exists() else None
    manifest = ({row['id']: row for row in read_jsonl(manifest_path)} if manifest_path else {})
    mcq_rows = read_jsonl(folder / 'mcq.jsonl')

    arms = args.arms
    if not arms:
        arms = sorted(p.name for p in (folder / 'runs').iterdir()
                      if (p / 'mcq' / 'predictions.jsonl').exists())

    base, counts = per_category(folder, args.base_arm, manifest, mcq_rows, args.field)
    categories = sorted(c for c in base if counts[c] >= args.min_rows)
    if not categories:
        raise SystemExit(f'no category has at least {args.min_rows} rows')
    print(f'{len(categories)} categories with at least {args.min_rows} rows: {categories}')
    print(f'the frozen base\'s accuracy on them: '
          f'{", ".join(f"{c} {base[c]:.1f}" for c in categories)}')
    print()
    print('A uniform shift would give a spread of 0.0 and no correlation with the base.')
    print()

    for arm in arms:
        if arm == args.base_arm:
            continue
        arm_acc, _ = per_category(folder, arm, manifest, mcq_rows, args.field)
        gains = {c: arm_acc[c] - base[c] for c in categories}
        spread = max(gains.values()) - min(gains.values())
        rho = spearman([base[c] for c in categories], [gains[c] for c in categories])
        line = '  '.join(f'{c} {gains[c]:+.1f}' for c in categories)
        print(f'{arm:14s} {line}')
        correlation = (f'Spearman(base accuracy, gain) {rho:+.3f}' if rho is not None
                       else 'Spearman(base accuracy, gain) not defined (too few categories)')
        print(f'{"":14s} spread {spread:.1f} pp   {correlation}')
        print()


if __name__ == '__main__':
    main()
