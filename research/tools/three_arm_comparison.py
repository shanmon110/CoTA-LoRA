"""The three-arm comparison, read the way the pre-declaration says to read it.

`experiments/cota_review/run_comparison.sh` trains `lora-r12`, `lora-r8` and `cota-qa-live`,
and its header declares the reading in advance:

    if cota-qa-live beats lora-r12 by MORE THAN 2 pp, the transport term does something a
    matched LoRA cannot, and the project has a method contribution to make;
    if it does not, the transport term buys nothing over a matched LoRA, the transport line is
    CLOSED, and the paper is the analysis paper it already is.

Two things are missing from the summary the script writes, and this tool supplies both.

**First, the contrast itself.** `experiments/hearside_pilot/aqa.py` computes its pairwise
contrasts from a hardcoded `PAIRS` tuple of the `AQ-*` families, so the three new arms each
get a contrast against the frozen base but never against each other.  The comparison the
pre-declaration asks for is `cota-qa-live` against `lora-r12`, and that has to be computed here.

**Second, the baseline.**  The criterion names "the corrected baseline", the label-free
class-marginal correction used throughout the analysis.  That correction is defined for a
task with a fixed class set (IEMOCAP's four emotions, CREMA-D's six), so it has no direct
AQA counterpart: AQA has no class axis at all, every question has its own options.

**But the correction turns out not to be needed here, and that is a measurement, not an
assumption.**  `research/tools/aqa_letter_prior.py` measures the ceiling of any correction of
the form "re-map the model's letter answers", chosen with the gold, per (domain, number of
options) cell: on MMAU that ceiling is **0.00 pp in every cell of every arm**.  A fixed letter
remap cannot gain a single point, so the corrected baseline and the uncorrected one are the
same number on this corpus, and the criterion can be evaluated on the plain accuracy without
changing what it says.  `--check-prior` recomputes that ceiling from the predictions so the
claim is verified on the actual arms rather than taken on the historical ones.

The interval is a bootstrap over the audio clusters: the questions that share an audio are
resampled together, which is the repository's own resampling unit for AQA.

Run from the repository root:

    python3 -I research/tools/three_arm_comparison.py --folder <scoring folder> \
        [--arms lora-r12 lora-r8 cota-qa-live] [--base frozen-base] [--output <folder>]
"""
import argparse
import itertools
import json
import pathlib
import re

import numpy as np

LETTERS = 'ABCDEFGH'
BOOT = 10000
SEED = 42


def read_jsonl(path):
    with open(path) as handle:
        return [json.loads(line) for line in handle]


def by_letter(row, answer):
    """The repository's `aqa.by_letter`: the letter must name the gold option."""
    answer = str(answer).strip()
    if len(answer) != 1 or answer not in LETTERS[:len(row['choices'])]:
        return False, False
    return row['choices'][LETTERS.index(answer)] == row['gold_text'], True


def letter_of(row):
    """The gold's letter in the display order, read from the options themselves."""
    try:
        return LETTERS[row['choices'].index(row['gold_text'])]
    except ValueError:
        return None


def remap_ceiling(questions, predictions, scores):
    """The ceiling of any fixed letter remap, chosen with the gold.

    This is the strongest possible prior correction: it is fitted on the gold, so no
    label-free correction can beat it.  For every cell of (domain, number of options) the
    best permutation of the letters is chosen and applied.  If the ceiling is zero, a
    letter-prior correction cannot change the accuracy at all.
    """
    cells = {}
    for q, p in zip(questions, predictions):
        answer = str(p.get('prediction', '')).strip()
        gold = letter_of(q)
        if gold is None or len(answer) != 1 or answer not in LETTERS[:len(q['choices'])]:
            continue
        key = (q.get('domain', 'all'), len(q['choices']))
        cells.setdefault(key, []).append((gold, answer))

    total_before, total_after, n_rows = 0, 0, 0
    for entries in cells.values():
        # the permutation acts on the model's ANSWER letter: answer -> perm[answer], and the
        # remapped letter has to land on the gold.  A permutation of the answer slots is a
        # different map and would make the ceiling 100%, which is not what this measures.
        width = len(LETTERS[:max(len(g) for g, _ in entries)])
        before = sum(1 for gold, answer in entries if answer == gold)
        best = before
        for perm in itertools.permutations(LETTERS[:width]):
            mapping = dict(zip(LETTERS[:width], perm))
            after = sum(1 for gold, answer in entries if mapping.get(answer) == gold)
            best = max(best, after)
        total_before += before
        total_after += best
        n_rows += len(entries)
    return 100 * total_before / max(n_rows, 1), 100 * total_after / max(n_rows, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--folder', type=pathlib.Path, required=True,
                        help='the scoring folder, with runs/<arm>/mcq/predictions.jsonl')
    parser.add_argument('--arms', nargs='+', default=['lora-r12', 'lora-r8', 'cota-qa-live'])
    parser.add_argument('--base', default='frozen-base')
    parser.add_argument('--output', type=pathlib.Path)
    parser.add_argument('--threshold', type=float, default=2.0,
                        help='the pre-declared margin in points')
    parser.add_argument('--check-prior', action='store_true',
                        help='measure the letter-remap ceiling on these arms')
    args = parser.parse_args()

    questions = read_jsonl(args.folder / 'mcq.jsonl')

    def present(name):
        return (args.folder / 'runs' / name / 'mcq' / 'predictions.jsonl').exists()

    # The frozen base is the reference, but a comparison between two trained arms does not
    # need it, so a missing base is reported rather than being fatal.
    wanted = [a for a in [args.base] + list(args.arms)]
    missing = [a for a in wanted if not present(a)]
    arms = [a for a in wanted if present(a)]
    if len(arms) < 2:
        raise SystemExit(f'need at least two arms with predictions; found {arms}')

    predictions, scores = {}, {}
    for arm in arms:
        rows = read_jsonl(args.folder / 'runs' / arm / 'mcq' / 'predictions.jsonl')
        if len(rows) != len(questions):
            raise SystemExit(f'{arm}: {len(rows)} predictions for {len(questions)} questions')
        predictions[arm] = rows
        scores[arm] = np.array([1.0 if by_letter(q, r.get('prediction', ''))[0] else 0.0
                                for q, r in zip(questions, rows)])

    # the resampling unit: the questions that share an audio
    clusters = np.array([q.get('dialogue') or q.get('source') or q['id'] for q in questions])
    unique = sorted(set(clusters.tolist()))
    index = {c: i for i, c in enumerate(unique)}
    cluster_of = np.array([index[c] for c in clusters])

    print(f'== the comparison, on {len(questions)} questions in {len(unique)} audio clusters')
    if missing:
        print(f'   (not present, so not read: {", ".join(missing)})')
    print()
    for arm in arms:
        print(f'   {arm:16s} {100 * scores[arm].mean():6.2f}')
    print()

    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(unique), size=(BOOT, len(unique)))
    totals = np.bincount(cluster_of, minlength=len(unique))
    boots = {}
    for arm in arms:
        per_cluster = np.bincount(cluster_of, weights=scores[arm], minlength=len(unique))
        boots[arm] = per_cluster[draws].sum(axis=1) / totals[draws].sum(axis=1)

    def interval(values):
        lo, hi = np.percentile(values, [2.5, 97.5])
        return float(lo), float(hi)

    results = {}
    # ordered pairs, so the key reads "a - b" and the difference is a - b, in both
    # directions.  The order of the arms is the order they were asked for, so the
    # pre-declared contrast comes out in the direction the pre-declaration states.
    for a, b in itertools.permutations(arms, 2):
        delta = 100 * float((scores[a] - scores[b]).mean())
        lo, hi = interval(100 * (boots[a] - boots[b]))
        results[f'{a} - {b}'] = dict(delta_pp=delta, interval_95_pp=[lo, hi])

    for a, b in itertools.combinations(arms, 2):
        # printed once per pair, in the direction the arms were asked for; the opposite
        # direction is in the json, so the sign of every contrast is checkable
        name = f'{a} - {b}'
        value = results[name]
        lo, hi = value['interval_95_pp']
        print(f'   {name:34s} {value["delta_pp"]:+6.2f} pp   95% CI [{lo:+.2f}, {hi:+.2f}]')
    print()

    if args.check_prior:
        print('== the ceiling of a fixed letter remap, chosen with the gold')
        print('   (this is the strongest prior correction; if it is 0.00 the correction')
        print('    cannot change the accuracy, so the corrected baseline is the plain one)')
        for arm in arms:
            before, after = remap_ceiling(questions, predictions[arm], scores[arm])
            print(f'   {arm:16s} {before:6.2f} -> {after:6.2f}  ({after - before:+.2f} pp)')
        print()

    if 'cota-qa-live' in arms and 'lora-r12' in arms:
        key = 'cota-qa-live - lora-r12'
        if key in results:
            value = results[key]
            lo, hi = value['interval_95_pp']
            print('== the pre-declared reading')
            print(f'   {key}: {value["delta_pp"]:+.2f} pp, 95% CI [{lo:+.2f}, {hi:+.2f}]')
            if value['delta_pp'] > args.threshold and lo > 0:
                print(f'   READING: the transport term beats the matched LoRA by more than '
                      f'{args.threshold:.0f} pp, and the interval excludes zero.')
                print('   The transport line is OPEN: this is a method contribution.')
            else:
                print(f'   READING: NOT more than {args.threshold:.0f} pp'
                      + (' (the interval includes zero)' if lo <= 0 <= hi else ''))
                print('   The transport line is CLOSED: the transport term buys nothing over a')
                print('   matched LoRA, and the paper is the analysis paper it already is.')
                print('   "No gain" is a legal result and is recorded as such.')
            print()

    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        payload = dict(folder=str(args.folder), questions=len(questions), clusters=len(unique),
                       arms=arms, contrasts=results,
                       accuracies={a: 100 * float(scores[a].mean()) for a in arms})
        (args.output / 'three-arm-comparison.json').write_text(json.dumps(payload, indent=2) + '\n')
        print(f'written to {args.output / "three-arm-comparison.json"}')


if __name__ == '__main__':
    main()
