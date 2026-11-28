"""The per-class edge-rewrite test on the emotion corpora.

The centre claim is that an adapter rewrites the model's output edge rather
than shifting accuracy everywhere by the same amount.  On the emotion corpora
the classes are known, so the test is sharp: the gain should land on the class
the frozen base is worst at, and the classes the base is strong on should pay.

`research/tools/emotion_class_shift.py` is the tool that runs it.  These tests
check the tool on data whose answer is known by construction.

The encoding the tool expects
------------------------------
`label` is the EMOTION's own canonical letter (A=angry, B=happy, C=sad,
D=neutral) and is constant across the four rotations of an utterance.
`option_order` says which letter sits in which slot for that rotation, and the
tool re-indexes the letter axis onto the emotion axis with it.  So for an
utterance of emotion `e`, the gold letter is `LETTERS[e]` wherever it happens to
sit, and the model's log-probability for the slot holding that letter is the
log-probability of answering `e`.
"""
import json
import subprocess
import sys
import pathlib

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
TOOL = REPO / 'research' / 'tools' / 'emotion_class_shift.py'
LETTERS = 'ABCD'


def build(tmp_path, arms):
    """A logits folder.

    `arms` maps an arm name to, for each of the four emotions, the number of
    utterances that arm gets right (out of the two utterances per emotion).
    """
    logs = tmp_path / 'logits'
    for arm, per_class_right in arms.items():
        rows = []
        for emotion in range(4):
            for utterance in range(2):
                for rotation in range(4):
                    # rotate the option order so the emotion's letter moves around the slots
                    order = list(LETTERS)
                    order = order[rotation:] + order[:rotation]
                    gold = LETTERS[emotion]
                    rows.append({
                        'id': f'e{emotion}u{utterance}#r{rotation}',
                        'label': gold,
                        'option_order': order,
                        'rotation': rotation,
                        'cluster': f'c{emotion}{utterance}',
                        'emotion': emotion,
                    })
        # The logits put the mass on the gold letter, except for the utterances this arm
        # gets wrong, where it puts the mass on a different letter.  `per_class_right`
        # counts UTTERANCES, not rows: an utterance is asked four times under four
        # option orders and is right or wrong for all four.
        # The columns of the logits are SLOTS, and the tool re-indexes a slot onto the
        # emotion it carries using this row's option order.  So the gold for an
        # utterance of emotion `e` is the SLOT whose letter is LETTERS[e], and that is
        # the slot the mass must sit on.
        z = np.full((len(rows), 4), -8.0)
        for i, row in enumerate(rows):
            emotion = row['emotion']
            utterance = int(row['id'].split('#')[0][-1])
            right = utterance < per_class_right.get(emotion, 0)
            gold_slot = row['option_order'].index(LETTERS[emotion])
            # When wrong, the mass must land on a slot that carries a DIFFERENT emotion
            # in this row's own order.  A fixed offset is not enough: the slot's emotion
            # depends on the option order, so the offset has to be checked, not assumed.
            if right:
                slot = gold_slot
            else:
                slot = next(s for s in range(4)
                            if s != gold_slot
                            and row['option_order'][s] != LETTERS[emotion])
            z[i, slot] = 8.0
            # the letter the model answered, under this rotation's order
            rows[i]['answer'] = row['option_order'][slot]
        folder = logs / arm / 'split'
        folder.mkdir(parents=True)
        np.save(folder / 'logits.npy', z)
        (folder / 'rows.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return logs


def run_tool(logs):
    result = subprocess.run([sys.executable, '-I', str(TOOL), '--logits', str(logs),
                             '--splits', 'split'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout


def arm_line(out, arm='arm'):
    lines = [l for l in out.splitlines() if l.strip().startswith(arm + ' ')]
    assert lines, out
    return lines[0]


def test_a_uniform_shift_has_no_spread(tmp_path):
    logs = build(tmp_path, {'frozen-base': {0: 2, 1: 2, 2: 2, 3: 2},
                             'arm': {0: 2, 1: 2, 2: 2, 3: 2}})
    out = run_tool(logs)
    line = arm_line(out)
    assert 'spread   0.0' in line, line


def test_a_rewrite_spreads_and_lands_on_the_weakest_class(tmp_path):
    """The base is worst at sad; the arm gains there and loses on angry."""
    logs = build(tmp_path, {'frozen-base': {0: 2, 1: 1, 2: 0, 3: 1},
                             'arm': {0: 1, 1: 1, 2: 2, 3: 1}})
    out = run_tool(logs)
    line = arm_line(out)
    # the spacing is the tool's, so compare on the numbers alone
    assert 'sad' in line and '+100.0' in line, line
    assert 'angry' in line and '-50.0' in line, line
    assert '150.0' in line, line
    assert 'the base is weakest on sad, the biggest gain is sad' in line, line


def test_the_base_is_read_on_the_same_rows_as_the_arm(tmp_path):
    """The base's per-class accuracies come out as the fixture put them.

    The frozen base is right on both angry utterances (100), on one of the two
    happy utterances (50), on none of the sad ones (0) and on one of the two
    neutral ones (50).
    """
    logs = build(tmp_path, {'frozen-base': {0: 2, 1: 1, 2: 0, 3: 1},
                             'arm': {0: 1, 1: 1, 2: 2, 3: 1}})
    out = run_tool(logs)
    base_line = [l for l in out.splitlines() if 'the frozen base per class' in l][0]
    assert 'angry 100.0' in base_line, base_line
    assert 'happy 50.0' in base_line, base_line
    assert 'sad 0.0' in base_line, base_line
    assert 'neutral 50.0' in base_line, base_line
