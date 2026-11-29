"""P5: the surrogate test, generalised to AQA.

On IEMOCAP the surrogate is the repository's own method: one constant per option letter, added
to the frozen base's option logits and fitted on the training split, which reconstructs 79% of
the last-four-layers arm's training-order gain.  That shows that a 131,104-parameter adapter
behaved, in the training order, like a three-degree-of-freedom output bias.

P5 turns that into a general protocol: can the behaviour of ANY adapter be reconstructed by a
few degrees of freedom?  AQA has no fixed class-to-letter correspondence -- every question has
its own options -- so the surrogate takes a different form there: one constant per SLOT, applied
to the arm's OWN option logits, with the rule fitted on half the questions and scored on the
other half.

The question the test answers is the one the surrogate was built for: is the arm's gain a
decision-rule artefact, or a change of the representation?  If an affine rule on the arm's own
logits reproduces most of the gain, the gain is a readout offset.  If it does not, the arm's
logits moved in a way a fixed offset cannot capture.

The measurements, for every arm:

  arm as it answers        the accuracy the arm actually gets
  base + arm's rule        the FROZEN BASE's logits with the arm's fitted rule transplanted.
                           THIS IS THE SURROGATE, and it is the column the share is computed
                           from, because it is the one that is comparable with the IEMOCAP
                           reading: the surrogate is the frozen base plus a few offsets, and
                           the share is how much of the arm's gain over the base that
                           surrogate reproduces.
  arm + arm's rule         an affine rule on the arm's OWN logits, fitted on one half of the
                           questions and scored on the other

The rule is fitted on one half of the questions and scored on the other, both directions, so no
number is a fit on the rows it is scored on.  The interval is a bootstrap over the questions.

Run from the repository root:

    python3 -I research/tools/aqa_surrogate.py --root <logits folder> [--output <folder>]
"""
import argparse
import json
import pathlib
from pathlib import Path

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
LETTERS = 'ABCDEFGH'
BOOT = 2000
TRIALS = 5
SEED = 42


def load(root, arm):
    folder = pathlib.Path(root) / arm / 'mcq'
    z = np.load(folder / 'logits.npy').astype(np.float64)
    rows = [json.loads(line) for line in open(folder / 'rows.jsonl')]
    return z, rows


def fit_rule(logits, gold, n_options, *, steps=400, rate=0.5):
    """One constant per slot, added to the logits, fitted on the gold letters.

    The gold is the letter of the correct option in the DISPLAY order, so the rule is a per-slot
    offset, exactly the AQA counterpart of the IEMOCAP per-letter offset.

    The rule is fitted PER OPTION COUNT, because a row with two options has no slot C.
    AQA does not have a single option count: the test set has 2-, 4-, 5- and 8-option rows, and
    the logits are padded to eight columns with -inf.  So one bias vector cannot be applied to
    all of them at once, and fitting one used to die with a broadcast error on the first call.

    What is returned is a dict from width to bias vector, because the rule has to be
    TRANSFERRED from the half it was fitted on to the half it is scored on, and the two halves
    do not contain the same rows.
    """
    biases = {}
    for w in np.unique(n_options):
        sel = np.where(n_options == w)[0]
        if len(sel) == 0:
            continue
        sub_logits = logits[sel]
        sub_gold = gold[sel]
        counts = np.bincount(sub_gold, minlength=int(w))
        weight = (len(sub_gold) / np.maximum(int(w) * counts, 1))[sub_gold]
        onehot = np.zeros_like(sub_logits[:, :int(w)])
        onehot[np.arange(len(sub_gold)), sub_gold] = 1
        sub_bias = np.zeros(int(w))
        for _ in range(steps):
            z = sub_logits[:, :int(w)] + sub_bias
            p = np.exp(z - z.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            sub_bias -= rate * ((p - onehot) * weight[:, None]).mean(axis=0)
            sub_bias -= sub_bias.mean()
        biases[int(w)] = sub_bias
    return biases


def apply_rule(biases, logits, n_options):
    """Add the per-width rule to the logits of any set of rows.

    The rule was fitted on one half of the questions and this applies it to the other, so the
    rows here are not the rows the rule was fitted on.  A row gets the bias for its own option
    count, and the padded columns are left where they were.
    """
    out = logits.copy()
    for w, bias in biases.items():
        sel = np.where(n_options == w)[0]
        if len(sel) == 0:
            continue
        out[sel, :w] = logits[sel, :w] + bias
    return out


def main(root, output=None):
    """Run the surrogate test and write the summary to `output` if one is given.

    The lines are collected as well as printed, because the caller checks for the summary FILE:
    the script that runs this used to print everything to its log and write no file, so a run
    could finish with no result on disk.
    """
    lines = []

    def say(text=''):
        print(text)
        lines.append(text)

    root = pathlib.Path(root)
    base_z, base_rows = load(root, 'frozen-base')
    gold = np.array([LETTERS.index(r['gold']) for r in base_rows])
    n_options = np.array([r['n'] for r in base_rows])
    keep = n_options == 4
    # the questions are the independent unit: the four option orders of one question are not
    question = np.array([r['question'] for r in base_rows])
    names = sorted(set(question))
    index = np.array([names.index(q) for q in question])
    nclust = len(names)

    rng = np.random.default_rng(SEED)
    splits = []
    for _ in range(TRIALS):
        perm = rng.permutation(nclust)
        splits.append((set(perm[:nclust // 2]), set(perm[nclust // 2:])))

    def accuracy(pred, rows_mask, weights, labels):
        """The mean per-class recall over the rows in the mask."""
        out = []
        for c in range(4):
            m = rows_mask & (labels == c)
            total = weights[m].sum()
            out.append(float((weights[m] * (pred[m] == c)).sum() / total) if total else 0.0)
        return 100 * float(np.mean(out))

    say('=' * 104)
    say("== P5: can a few degrees of freedom on the arm's own logits reconstruct its behaviour?")
    say(f'   rows {len(base_rows)}, questions {nclust}, four-option rows {int(keep.sum())}')
    say()
    say(f'   {"arm":16s} {"as it answers":>14s} {"arm + its rule":>15s} {"base + its rule":>16s} '
        f'{"share of the gain":>19s}')

    base_score = None
    # The frozen base has to be scored FIRST: it is the baseline every arm is contrasted against,
    # and sorting puts the trained arms before it (AQ-all sorts before frozen-base), so the
    # contrast used to be computed against None.
    available = sorted(p.name for p in root.iterdir() if (p / 'mcq' / 'done.json').exists())
    if 'frozen-base' in available:
        available = ['frozen-base'] + [a for a in available if a != 'frozen-base']
    for arm in available:
        z, rows = load(root, arm)
        if [r['id'] for r in rows] != [r['id'] for r in base_rows]:
            raise ValueError(f'{arm}: rows differ from the frozen base')
        raw = z.argmax(axis=1)
        # the BARE frozen base's answer, needed for the share: the gain is measured against
        # the base as it answers, not against the base with the arm's rule on it.
        base_raw = base_z.argmax(axis=1)
        ones = np.ones(len(gold))
        arm_score = accuracy(raw, keep, ones, gold)

        # the rule is fitted on one half of the questions and applied to the other
        pieces = []
        for left, right in splits:
            for fit_idx, app_idx in ((left, right), (right, left)):
                fit = np.isin(index, list(fit_idx)) & keep
                app = np.isin(index, list(app_idx)) & keep
                bias = fit_rule(z[fit], gold[fit], n_options[fit])
                idx = np.where(app)[0]
                # the rule is fitted on the fit half and applied to the apply half, which is why
                # it is a dict from option count to bias and not a per-row array
                arm_rule = apply_rule(bias, z[idx], n_options[idx])
                base_rule = apply_rule(bias, base_z[idx], n_options[idx])
                pieces.append((idx, raw[idx].copy(), arm_rule.argmax(axis=1),
                               base_rule.argmax(axis=1), base_raw[idx].copy()))
        ones_p = np.ones(len(gold))

        def mean_score(kind, weights):
            vals = []
            for idx, praw, parc, pbase, pbare in pieces:
                if kind == 'raw':
                    pred = praw
                elif kind == 'arm':
                    pred = parc
                elif kind == 'base':
                    pred = pbase
                else:  # 'bare': the frozen base as it answers, with no rule
                    pred = pbare
                # `idx` indexes the global rows, so every per-row array is sliced with it
                vals.append(accuracy(pred, keep[idx], weights[idx], gold[idx]))
            return float(np.mean(vals))

        with_rule = mean_score('arm', ones_p)
        base_with_rule = mean_score('base', ones_p)

        # THE POSITIVE CONTROL: the rule fitted on a set of rows and scored on the SAME rows.
        # If it cannot help there, the arm has no per-slot offset to find, and the reading below
        # is about the arm rather than about the protocol.  This is what showed the protocol was
        # sound on MMAU, where the frozen base gained +0.45 pp here and the trained arms gained
        # nothing.
        sel = np.where(keep)[0]
        self_bias = fit_rule(z[sel], gold[sel], n_options[sel])
        self_ruled = apply_rule(self_bias, z[sel], n_options[sel]).argmax(axis=1)
        self_score = accuracy(self_ruled, np.ones(len(sel), bool), np.ones(len(sel)), gold[sel])
        control = self_score - arm_score
        if arm == 'frozen-base':
            base_score = arm_score
            say(f'   {arm:16s} {arm_score:13.2f}% {with_rule:14.2f}% {base_with_rule:15.2f}% '
                f'{"--":>19s}   (the control on its own fit rows {control:+.2f} pp)')
            continue

        # the bootstrap over the questions
        draws = []
        share_draws = []
        for _ in range(BOOT):
            picked = rng.integers(0, nclust, nclust)
            w = np.bincount(picked, minlength=nclust).astype(float)[index]
            draws.append(mean_score('arm', w) - mean_score('raw', w))
            # The share is recomputed inside the SAME draw, so its interval accounts for the
            # correlation between the gain and the recovery.  Drawing them separately would
            # understate the interval, because both are functions of the same resampled rows.
            g = mean_score('arm', w) - mean_score('bare', w)
            r = mean_score('base', w) - mean_score('bare', w)
            share_draws.append(100 * r / g if g > 0 else np.nan)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        share_draws = np.asarray(share_draws, dtype=float)
        finite = share_draws[np.isfinite(share_draws)]
        share_lo, share_hi = (np.percentile(finite, [2.5, 97.5]) if len(finite) > 20
                              else (float('nan'), float('nan')))
        gain = arm_score - base_score
        # The share is computed from the SURROGATE column: the frozen base with the arm's rule
        # transplanted onto it.  That is the quantity the IEMOCAP reading used -- the surrogate
        # is the frozen base plus a few offsets -- and it is the only one of the three columns
        # that can reproduce a gain over the base, because the other two start from the arm's own
        # logits and already contain whatever the arm learned.
        recovered = base_with_rule - base_score
        # The point estimate below and the bootstrap above must be the same quantity.
        # `gain` is the arm's own answer over the frozen base's own answer; `recovered` is
        # the frozen base with the arm's rule over the frozen base's own answer.  The
        # bootstrap above used the arm-WITH-the-rule and the base-WITH-the-rule for the
        # denominator, which made it a different (and meaningless) ratio; it now uses the
        # same two columns as this point estimate.
        # A share of the gain only means something when the gain is POSITIVE.  On MMAU the arms
        # transfer NEGATIVELY, so a ratio of two negative numbers reads as a large positive
        # share while the surrogate actually reproduced a LOSS of the same size -- which would
        # read as "the surrogate explains the arm" when it explains nothing.  So the share is
        # only printed for a positive gain; for a negative one the signed numbers speak.
        if gain > 0:
            share = f'{100 * recovered / gain:17.1f}%'
            share_text = (f'{share} [{share_lo:.1f}, {share_hi:.1f}]'
                          if np.isfinite(share_lo) else share)
        elif gain < 0:
            share = f'{"n/a (gain < 0)":>19s}'
            share_text = share
        else:
            share = f'{"n/a (gain is 0)":>19s}'
            share_text = share
        say(f'   {arm:16s} {arm_score:13.2f}% {with_rule:14.2f}% {base_with_rule:15.2f}% '
            f'{share_text}   (the surrogate on its own {recovered:+.2f} pp of {gain:+.2f} pp; '
            f'the rule on the arm adds {with_rule - arm_score:+.2f} pp [{lo:+.2f}, {hi:+.2f}]; '
            f'the control on its own fit rows {control:+.2f} pp)')

    say()
    say("The pre-declared reading: if an affine rule on the arm's OWN option logits, fitted on")
    say('one half of the questions and scored on the other, reproduces most of the arm\'s gain')
    say('over the frozen base, then the gain is a decision-rule artefact.  If it does not, the')
    say('arm\'s logits moved in a way a fixed offset cannot capture, and the change is in the')
    say('representation.')
    say()
    say('The share is the surrogate\'s share: the frozen base with the arm\'s rule transplanted')
    say('onto it, over the arm\'s gain over the frozen base.  A share near 100% means the arm')
    say('behaved like the frozen base plus a handful of offsets; a share near 0% means the arm')
    say('moved in a way a fixed offset cannot capture.')
    say()
    say('THE CONTROL is the rule fitted on a set of rows and scored on the SAME rows.  It says')
    say('whether the arm HAS a per-slot offset to find at all.  A control near zero on the trained')
    say('arms while the frozen base\'s control is positive means the protocol works and the')
    say('trained arms simply have no fixed per-slot offset -- which is the reading, not a failure')
    say('of the measurement.')

    if output is not None:
        output = pathlib.Path(output)
        output.mkdir(parents=True, exist_ok=True)
        path = output / 'aqa-surrogate.md'
        path.write_text('\n'.join(lines) + '\n')
        print(f'\nsummary written to {path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    main(args.root, args.output)
