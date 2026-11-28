"""Does learning more make an adapter transfer less?

The project has established two things separately:

  * on the distribution it was trained on, an adapter gains a lot
    (held-out AVQA: +6.11 to +8.05 over the frozen base);
  * on another corpus, the same adapter loses
    (MMAU: -1 to -4.6).

The pre-declaration in `research/p2-pre-declaration-20261129.md` asks whether
those are two sides of one thing: whether the amount an adapter learns predicts
how badly it transfers.  The null is that the two are unrelated, so the rank
correlation is zero.  The prediction is that the correlation is negative, so
the more an adapter learns the more corpus-specific its rewrite becomes.

The reading has three outcomes and only one of them is a confirmation:
HELD, NOT HELD, and INCONCLUSIVE.  NOT HELD is a legal result and means the
two measurements are independent.

The reading has to be reported twice: with and without the last-four-layer
arm.  That arm is both the one that learns least and the one that transfers
best, so it is the one most likely to be carrying the correlation on its own,
and if it is, the correlation is not a general law.

Run from the repository root:

    python3 -I research/tools/learn_vs_transfer.py --avqa <folder> [--mmau <folder>]
"""
import argparse
import json
import pathlib

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_AVQA = pathlib.Path('/root/autodl-fs/CoTA-LoRA/hearside-avqa-same-dist-20261128-175512/avqa')


def read_jsonl(path):
    with open(path) as handle:
        return [json.loads(line) for line in handle]


def gain_against_base(folder, base_arm):
    """Every arm's accuracy difference from the frozen base, in percent."""
    runs = folder / 'runs'
    base_path = runs / base_arm / 'mcq' / 'predictions.jsonl'
    if not base_path.exists():
        raise SystemExit(f'no base predictions at {base_path}')
    base = read_jsonl(base_path)
    base_ok = np.array([row['is_correct'] for row in base], float)
    out = {}
    for arm in sorted(p.name for p in runs.iterdir() if p.is_dir()):
        path = runs / arm / 'mcq' / 'predictions.jsonl'
        if not path.exists():
            continue
        rows = read_jsonl(path)
        if len(rows) != len(base):
            continue
        ok = np.array([row['is_correct'] for row in rows], float)
        out[arm] = 100 * (ok - base_ok).mean()
    return out


def spearman(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    rx = {i: r for r, i in enumerate(sorted(range(n), key=lambda i: xs[i]))}
    ry = {i: r for r, i in enumerate(sorted(range(n), key=lambda i: ys[i]))}
    d2 = sum((rx[i] - ry[i]) ** 2 for i in range(n))
    return 1 - 6 * d2 / (n * (n * n - 1))


def permutation_p(xs, ys, rng, draws=10000):
    """The two-sided permutation test on the rank correlation.

    Under the null the pairing between the two measurements is arbitrary, so
    every permutation of one series is as likely as any other.
    """
    observed = spearman(xs, ys)
    if observed is None:
        return None, None
    count = 0
    for _ in range(draws):
        shuffled = list(ys)
        rng.shuffle(shuffled)
        value = spearman(xs, shuffled)
        if value is not None and abs(value) >= abs(observed) - 1e-12:
            count += 1
    return observed, (count + 1) / (draws + 1)


def smallest_reachable_p(n):
    """The smallest two-sided permutation p a sample of n points can produce.

    With n points there are n! permutations, and the two that reverse the order
    completely both give the largest possible absolute correlation, so the
    smallest p a test can reach is 2/n!.  Below five points that is larger than
    the usual 0.05, and the criterion is then unreachable however strong the
    effect is.  Saying so is the point: a reading that reports "not significant"
    for a perfect correlation of four points has to say why.
    """
    import math
    return 2.0 / math.factorial(n) if n <= 7 else 0.0


def family_of(arm):
    """The condition an arm belongs to: the seed suffix is dropped."""
    for suffix in ('-s43', '-s44', '-s45'):
        if arm.endswith(suffix):
            return arm[:-len(suffix)]
    return arm


def report(name, pairs):
    """pairs is a list of (arm, learned, transferred).

    Two readings are reported, because the arms are not independent points: the
    seeds of one condition are repeated measurements of one thing, and counting
    them as separate conditions inflates the sample.  The family reading
    averages the seeds of each condition first, and it is the primary one.
    """
    if len(pairs) < 4:
        print(f'{name}: only {len(pairs)} arms, too few to read (INCONCLUSIVE)')
        return
    families = {}
    for arm, learned, transferred in pairs:
        families.setdefault(family_of(arm), []).append((learned, transferred))

    xs = [p[1] for p in pairs]
    ys = [p[2] for p in pairs]
    rng = np.random.default_rng(0)
    rho, p = permutation_p(xs, ys, rng)
    direction = 'negative' if rho < 0 else 'positive'
    print(f'{name}, every arm as its own point (n = {len(pairs)}):')
    print(f'   Spearman(learned, transferred) = {rho:+.3f}   permutation p = {p:.4f}   ({direction})')
    print(f'   the arms: ' + ', '.join(f'{a} {x:+.1f}/{y:+.1f}' for a, x, y in pairs))
    print()

    family_points = [(name_, float(np.mean([x for x, _ in v])), float(np.mean([y for _, y in v])))
                     for name_, v in sorted(families.items())]
    if len(family_points) < 4:
        print(f'{name}, by condition: only {len(family_points)} conditions, too few (INCONCLUSIVE)')
        print()
        return
    fx = [q[1] for q in family_points]
    fy = [q[2] for q in family_points]
    rho_f, p_f = permutation_p(fx, fy, np.random.default_rng(0))
    print(f'{name}, by condition, the seeds averaged first (n = {len(family_points)} conditions):')
    for name_, x, y in family_points:
        print(f'   {name_:12s} learned {x:+6.2f}   transferred {y:+6.2f}   '
              f'({len(families[name_])} seed(s))')
    print(f'   Spearman(learned, transferred) = {rho_f:+.3f}   permutation p = {p_f:.4f}   '
          f'({"negative" if rho_f < 0 else "positive"})')
    floor = smallest_reachable_p(len(family_points))
    if p_f < 0.05 and rho_f < 0:
        print('   reading: HELD -- the more an adapter learns, the less it transfers')
    elif p_f < 0.05:
        print('   reading: NOT HELD -- the correlation runs the other way')
    elif floor > 0.05:
        print(f'   reading: NOT HELD -- and the criterion was unreachable anyway: with '
              f'{len(family_points)} points the smallest p a permutation test can produce is '
              f'{floor:.3f}, which is above 0.05.')
        print('   So this reading is INCONCLUSIVE on the sample size, not on the effect.')
    else:
        print('   reading: NOT HELD -- the two measurements are independent')
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--avqa', type=pathlib.Path, default=DEFAULT_AVQA)
    parser.add_argument('--mmau', type=pathlib.Path)
    parser.add_argument('--base-arm', default='frozen-base')
    args = parser.parse_args()

    learned = gain_against_base(args.avqa, args.base_arm)
    print(f'the learned amount, on the held-out AVQA (the distribution it was trained on):')
    for arm, value in learned.items():
        print(f'   {arm:16s} {value:+6.2f}')
    print()

    if args.mmau is None:
        print('no --mmau folder given, so there is nothing to correlate against')
        print('the transferred amount needs the cross-corpus scoring folder')
        return

    transferred = gain_against_base(args.mmau, args.base_arm)
    shared = sorted(set(learned) & set(transferred) - {args.base_arm})
    pairs = [(arm, learned[arm], transferred[arm]) for arm in shared]
    print(f'the arms scored on both: {shared}')
    print()
    report('with every arm', pairs)
    without = [p for p in pairs if not p[0].startswith('AQ-last4')]
    report('without the last-four-layer arm', without)
    print('The reading has to be reported both ways: that arm is both the one that')
    print('learns least and the one that transfers best, so it can carry the')
    print('correlation by itself, and if it does, this is not a general law.')


if __name__ == '__main__':
    main()
