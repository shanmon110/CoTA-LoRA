"""The held-out AVQA arm table, with a clip-clustered bootstrap.

Every arm is scored on the same held-out AVQA questions, so the comparison
against the frozen base is paired: each row is one question under one option
order, and the difference is computed per row before it is averaged.  The
resampling unit is the AUDIO CLIP, because several questions can share a clip
and the questions inside one clip are not independent.

What this decides
-----------------
The pre-declared criterion for the held-out AVQA run was: if an adapter does
not fall below the frozen base on the held-out set, then the negative transfer
seen on the other corpus is CROSS-CORPUS rather than CROSS-TASK.  A gain here
is therefore evidence that the adapter learned something, and a null here
means that arm learned nothing.

Run from the repository root:

    python3 -I research/tools/avqa_arm_table.py --run <folder> [--arms ...]

`<folder>` is the AVQA folder of a run, the one that holds `mcq.jsonl` and
`runs/<arm>/mcq/predictions.jsonl`.
"""
import argparse
import json
import pathlib

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_RUN = pathlib.Path('/root/autodl-fs/CoTA-LoRA/hearside-avqa-same-dist-20261128-175512/avqa')


def read_jsonl(path):
    with open(path) as handle:
        return [json.loads(line) for line in handle]


def clip_of(row_id):
    """The audio clip a row belongs to.

    The row ids are `<question>#s<order>`; the clip is keyed on the question's
    own id, because one question is asked about one clip.
    """
    return row_id.split('#')[0]


def order_of(row_id):
    """Which option order the row was asked under."""
    tail = row_id.rsplit('#', 1)[-1]
    return tail if tail.startswith('s') else 's0'


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=pathlib.Path, default=DEFAULT_RUN)
    parser.add_argument('--base-arm', default='frozen-base')
    parser.add_argument('--arms', nargs='*')
    parser.add_argument('--bootstrap', type=int, default=2000)
    args = parser.parse_args()

    runs = args.run / 'runs'
    available = sorted(p.name for p in runs.iterdir()
                       if (p / 'mcq' / 'predictions.jsonl').exists())
    # Every arm that has a folder is listed, even one with no predictions yet, so an
    # arm that has not finished cannot be mistaken for an arm that was left out.
    every = sorted(p.name for p in runs.iterdir() if p.is_dir())
    arms = args.arms or every

    base_rows = read_jsonl(runs / args.base_arm / 'mcq' / 'predictions.jsonl')
    base_ok = np.array([row['is_correct'] for row in base_rows], float)
    clips = np.array([clip_of(row['id']) for row in base_rows])
    orders = np.array([order_of(row['id']) for row in base_rows])
    unique_clips = sorted(set(clips))
    clip_index = np.array([unique_clips.index(c) for c in clips])

    print(f'{"arm":16s} {"acc":>7s} {"diff":>8s}   95% CI (clip bootstrap)   per-order diff')
    print('-' * 100)
    rng = np.random.default_rng(0)
    for arm in arms:
        path = runs / arm / 'mcq' / 'predictions.jsonl'
        if not path.exists():
            print(f'{arm:16s}   (no predictions yet)')
            continue
        rows = read_jsonl(path)
        if len(rows) != len(base_rows):
            print(f'{arm:16s}   (incomplete: {len(rows)} of {len(base_rows)} rows)')
            continue
        ok = np.array([row['is_correct'] for row in rows], float)
        diff = ok - base_ok
        boots = []
        for _ in range(args.bootstrap):
            weights = np.bincount(rng.integers(0, len(unique_clips), len(unique_clips)),
                                   minlength=len(unique_clips)).astype(float)
            boots.append(100 * np.sum(weights[clip_index] * diff) / np.sum(weights[clip_index]))
        low, high = np.percentile(boots, [2.5, 97.5])
        per_order = '  '.join(f'{o} {100 * diff[orders == o].mean():+.2f}'
                               for o in sorted(set(orders)))
        print(f'{arm:16s} {100 * ok.mean():7.2f} {100 * diff.mean():+8.2f}   '
              f'[{low:+.2f}, {high:+.2f}]   {per_order}')
    print()
    print('The resampling unit is the audio clip, and the difference is paired per row.')
    print('A row that is neither right nor wrong for both arms contributes zero.')


if __name__ == '__main__':
    main()
