"""Per-class gains on the emotion corpora: is the adapter rewriting edges?

The centre claim of this project is that an adapter REWRITES the model's output
edge rather than shifting accuracy everywhere by the same amount.  On the emotion
corpora the classes are known, so the test is sharp: if the adapter merely added
a constant advantage, every class would gain the same.  If it rewrote a
boundary, the gain would land on the class the frozen base is weakest at, and the
classes the base is strong on would pay for it.

This tool computes that, using the repository's own indexing (the option letters
are re-indexed so that axis 1 is the emotion a slot carries, not the slot
itself), so the numbers are directly comparable with the recorded UAR.

It also reports the label-free prior correction
-------------------------------------------------
An adapter could gain accuracy by learning a prior over which emotion to answer
with, without learning anything about the audio at all.  The correction
subtracts, for each rotation, the mean log-probability of each emotion over the
OTHER half of the clusters, so any constant per-emotion offset is removed.  The
mean is fitted on one half and applied to the other, so no utterance
contributes to its own correction.  A reading that survives this is about the
audio, not about a prior.

Run from the repository root:

    python3 -I research/tools/emotion_class_shift.py [--logits <folder>] [--splits ...]

The default logits folder is the recorded letters run.
"""
import argparse
import json
import pathlib

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_LOGS = REPO / 'experiments' / 'hearside_pilot' / 'results' / 'letters-20261125-170918' / 'logits'
LETTERS = 'ABCD'
EMOTIONS = ('angry', 'happy', 'sad', 'neutral')


def log_softmax(z):
    m = z.max(1, keepdims=True)
    return z - m - np.log(np.exp(z - m).sum(1, keepdims=True))


def prepare(folder):
    """(utterances, rotations, emotions) log-probability, the utterance labels, and
    the half of the clusters each utterance belongs to.

    This is the same indexing the repository uses: an utterance is asked the same
    question under four option orders, and the letter a slot carries changes with
    the order, so the letter axis has to be re-indexed onto the emotion axis
    before the classes can be compared.
    """
    z = np.load(folder / 'logits.npy').astype(np.float64)
    rows = [json.loads(line) for line in (folder / 'rows.jsonl').open()]
    labels = np.array([LETTERS.index(row['label']) for row in rows])
    order = np.array([[LETTERS.index(c) for c in row['option_order']] for row in rows])
    rotation = np.array([row['rotation'] for row in rows])
    utterances = np.array([row['id'].rsplit('#', 1)[0] for row in rows])
    clusters = np.array([row.get('cluster', row['id'].rsplit('#', 1)[0]) for row in rows])
    names = sorted(set(utterances))
    index = np.array([names.index(u) for u in utterances])
    utterance_labels = np.zeros(len(names), int)
    utterance_labels[index] = labels
    # the cluster of each utterance, and the half of the clusters it belongs to
    utterance_clusters = np.empty(len(names), object)
    utterance_clusters[index] = clusters
    unique = sorted(set(utterance_clusters))
    halves = np.array([unique.index(c) % 2 for c in utterance_clusters])
    emotions = np.zeros((len(names), 4, 4))
    logp = log_softmax(z)
    for i in range(len(rows)):
        emotions[index[i], rotation[i], order[i]] = logp[i]
    return emotions, utterance_labels, halves


def per_class(predicted, labels):
    """Accuracy per emotion class, in percent."""
    hits = (predicted == labels[:, None]).astype(float)
    out = {}
    for c in range(4):
        mask = labels == c
        out[c] = 100 * hits[mask].sum() / (mask.sum() * hits.shape[1])
    return out


def prior_corrected(emotions, halves):
    """The label-free correction, fitted on one half of the clusters and applied to
    the other, so no utterance contributes to its own correction."""
    predicted = np.zeros(emotions.shape[:2], int)
    for half in (0, 1):
        fit = halves != half
        apply = halves == half
        predicted[apply] = (emotions[apply] - emotions[fit].mean(0, keepdims=True)).argmax(2)
    return predicted


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--logits', type=pathlib.Path, default=DEFAULT_LOGS)
    parser.add_argument('--splits', nargs='*', default=['session4', 'cremad'])
    parser.add_argument('--base-arm', default='frozen-base')
    args = parser.parse_args()

    for split in args.splits:
        print('=' * 100)
        print(f'== {split}')
        base_emotions, base_labels, base_halves = prepare(args.logits / args.base_arm / split)
        base = per_class(base_emotions.argmax(2), base_labels)
        base_corrected = per_class(prior_corrected(base_emotions, base_halves), base_labels)
        print('   the frozen base per class: '
              + '  '.join(f'{EMOTIONS[c]} {base[c]:.1f}' for c in range(4)))
        print('   after the label-free prior correction: '
              + '  '.join(f'{EMOTIONS[c]} {base_corrected[c]:.1f}' for c in range(4)))
        print()
        for model in sorted(p.name for p in args.logits.iterdir()):
            folder = args.logits / model / split
            if not (folder / 'logits.npy').exists():
                continue
            emotions, labels, halves = prepare(folder)
            after = per_class(emotions.argmax(2), labels)
            after_corrected = per_class(prior_corrected(emotions, halves), labels)
            gains = {c: after[c] - base[c] for c in range(4)}
            gains_corrected = {c: after_corrected[c] - base_corrected[c] for c in range(4)}
            spread = max(gains.values()) - min(gains.values())
            spread_corrected = max(gains_corrected.values()) - min(gains_corrected.values())
            weakest = min(base, key=lambda c: base[c])
            biggest = max(gains, key=lambda c: gains[c])
            biggest_corrected = max(gains_corrected, key=lambda c: gains_corrected[c])
            print(f'   {model:18s} ' + '  '.join(f'{EMOTIONS[c]} {gains[c]:+6.1f}' for c in range(4))
                  + f'   spread {spread:5.1f}'
                  + f'   the base is weakest on {EMOTIONS[weakest]}, the biggest gain is {EMOTIONS[biggest]}')
            print(f'   {"":18s} ' + '  '.join(f'{EMOTIONS[c]} {gains_corrected[c]:+6.1f}' for c in range(4))
                  + f'   spread {spread_corrected:5.1f}'
                  + f'   the biggest gain is {EMOTIONS[biggest_corrected]}'
                  + '   (after the prior correction)')
        print()
    print('A uniform shift would give a spread of 0.0 and no class singled out.')
    print('An edge rewrite gives a large spread, and the gain lands where the base is weakest.')
    print('A gain that survives the prior correction is about the audio, not about a prior.')


if __name__ == '__main__':
    main()
