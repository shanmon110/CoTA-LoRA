"""The open-ended generation readings, and the formatting artifacts in them.

The held-out AVQA run produces both a closed-set prediction (a letter) and an
open-ended one (the answer text).  The open-ended side needs a scoring rule,
and the choice of rule matters more than one would expect: an adapter can
learn a formatting habit -- a leading bullet, say -- and a strict rule that
demands the prediction equal the gold text will score that habit as a large
loss of ability, while a rule that strips the habit will not.

This tool reports every rule side by side, together with how often each arm
emits the artifact, so the two can never be confused for one another.

Run from the repository root:

    python3 -I research/tools/open_ended_rules.py --run <folder> [--arms ...]

`<folder>` is the AVQA folder of a run, the one that holds
`runs/<arm>/text/predictions.jsonl`.
"""
import argparse
import json
import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_RUN = pathlib.Path('/root/autodl-fs/CoTA-LoRA/hearside-avqa-same-dist-20261128-175512/avqa')

BULLET = re.compile(r'^\s*[\-\*•]')
SPOKEN_PREFIX = re.compile(r'^(the\s+)?answer\s+is\s*:?\s*', re.IGNORECASE)


def normalise(text):
    return re.sub(r'\s+', ' ', str(text).strip().lower()).strip()


def strip_formatting(text):
    """Remove the habits an adapter can pick up that carry no meaning."""
    text = str(text).strip()
    text = BULLET.sub('', text)
    text = SPOKEN_PREFIX.sub('', text)
    return normalise(text)


def read_jsonl(path):
    with open(path) as handle:
        return [json.loads(line) for line in handle]


def score(rows):
    """Every rule, plus how often the bullet appears."""
    n = len(rows)
    strict = sum(normalise(r['prediction']) == normalise(r['reference']) for r in rows)
    stripped = sum(strip_formatting(r['prediction']) == normalise(r['reference']) for r in rows)
    prefix = sum(normalise(r['reference']) in normalise(r['prediction']) for r in rows)
    bulleted = sum(1 for r in rows if BULLET.match(str(r['prediction'])))
    return {'n': n, 'strict': 100 * strict / n, 'stripped': 100 * stripped / n,
            'prefix': 100 * prefix / n, 'bulleted': 100 * bulleted / n}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=pathlib.Path, default=DEFAULT_RUN)
    parser.add_argument('--base-arm', default='frozen-base')
    parser.add_argument('--arms', nargs='*')
    args = parser.parse_args()

    runs = args.run / 'runs'
    arms = args.arms or sorted(p.name for p in runs.iterdir()
                                if (p / 'text' / 'predictions.jsonl').exists())
    readings = {}
    for arm in arms:
        path = runs / arm / 'text' / 'predictions.jsonl'
        if not path.exists():
            continue
        readings[arm] = score(read_jsonl(path))

    print(f'{"arm":18s} {"bulleted":>9s} {"strict":>7s} {"stripped":>9s} {"prefix":>7s}')
    print('-' * 60)
    for arm, r in readings.items():
        print(f'{arm:18s} {r["bulleted"]:8.1f}% {r["strict"]:7.2f} {r["stripped"]:9.2f} {r["prefix"]:7.2f}')

    if args.base_arm in readings:
        base = readings[args.base_arm]
        print()
        print(f'difference from {args.base_arm}, in pp:')
        print(f'{"arm":18s} {"strict":>8s} {"stripped":>9s} {"prefix":>7s}')
        print('-' * 50)
        for arm, r in readings.items():
            if arm == args.base_arm:
                continue
            print(f'{arm:18s} {r["strict"] - base["strict"]:+8.2f} '
                  f'{r["stripped"] - base["stripped"]:+9.2f} {r["prefix"] - base["prefix"]:+7.2f}')
    print()
    print('A difference that only appears under the strict rule is a formatting habit,')
    print('not a change of ability: the bullet-stripped rule is the one to read.')


if __name__ == '__main__':
    main()
