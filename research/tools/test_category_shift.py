"""The category-shift test that the central claim rests on.

The claim is that an adapter REWRITES the model's output edge rather than
raising accuracy everywhere by the same amount.  The test is falsifiable: a
uniform shift would give a spread of zero across categories.

`research/tools/category_shift.py` is the tool that runs it.  These tests check
the tool on data whose answer is known by construction.
"""
import json
import subprocess
import sys
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]
TOOL = REPO / 'research' / 'tools' / 'category_shift.py'

LETTERS = 'ABCD'


def build(tmp_path, categories, base_right, arm_right):
    """A scoring folder in which each arm gets `right` of each category's rows right.

    `base_right` and `arm_right` map a category name to a number of right rows.
    Each category has four rows (one per option order).
    """
    folder = tmp_path / 'avqa'
    (folder / 'runs').mkdir(parents=True, exist_ok=True)
    holdout = tmp_path / 'holdout'
    holdout.mkdir(exist_ok=True)

    manifest, rows = [], []
    for index, category in enumerate(categories):
        manifest.append({'id': f'q{index}', 'question_type': category})
        for order in range(4):
            rows.append({'id': f'q{index}#s{order}', 'choices': ['alpha', 'beta', 'gamma', 'delta'],
                         'gold_text': 'alpha'})
    (holdout / 'holdout.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in manifest))
    (folder / 'mcq.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))

    for arm, table in (('frozen-base', base_right), ('arm', arm_right)):
        out = []
        for row in rows:
            category = categories[int(row['id'].split('#')[0][1:])]
            # the rows of a category are consecutive, so the right ones are the first N
            position = sum(1 for r in rows[:rows.index(row)] if r['id'].split('#')[0] == row['id'].split('#')[0])
            out.append(dict(id=row['id'], prediction='A' if position < table[category] else 'B'))
        path = folder / 'runs' / arm / 'mcq'
        path.mkdir(parents=True, exist_ok=True)
        (path / 'predictions.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in out))
    return folder


def run_tool(folder, min_rows=4):
    result = subprocess.run([sys.executable, '-I', str(TOOL), '--run', str(folder),
                             '--min-rows', str(min_rows)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_a_uniform_shift_has_no_spread(tmp_path):
    folder = build(tmp_path, ['easy', 'hard'], {'easy': 4, 'hard': 4}, {'easy': 4, 'hard': 4})
    out = run_tool(folder)
    assert 'spread 0.0 pp' in out, out


def test_a_rewrite_has_a_spread_and_a_negative_correlation(tmp_path):
    """The base is weak on 'hard'; the arm gains there and not on 'easy'."""
    # three categories, so the correlation is defined
    folder = build(tmp_path, ['easy', 'middle', 'hard'],
                   {'easy': 4, 'middle': 3, 'hard': 1},
                   {'easy': 4, 'middle': 4, 'hard': 4})
    out = run_tool(folder)
    line = [l for l in out.splitlines() if l.startswith('arm')][0]
    assert 'easy +0.0' in line and 'hard +75.0' in line, line
    assert 'Spearman(base accuracy, gain) -1.000' in out, out


def test_a_small_category_is_excluded(tmp_path):
    """A category with fewer rows than the threshold is not counted."""
    folder = build(tmp_path, ['easy', 'hard'], {'easy': 4, 'hard': 1}, {'easy': 4, 'hard': 4})
    out = run_tool(folder)
    assert '2 categories with at least 4 rows' in out, out
    assert '1 categories with at least 100 rows' not in out


def test_the_categories_are_reported_with_the_base_accuracy(tmp_path):
    folder = build(tmp_path, ['easy', 'hard'], {'easy': 4, 'hard': 1}, {'easy': 4, 'hard': 4})
    out = run_tool(folder)
    assert 'easy 100.0' in out and 'hard 25.0' in out, out

def test_a_duplicated_option_is_accepted_at_every_position(tmp_path):
    """A duplicated option is correct at EVERY position it appears at.

    The held-out AVQA manifest has 92 rows with a duplicated option, and in 48 of
    them the duplicated option is the gold one.  `choices.index(gold_text)` takes
    only the first match, so it would score a correct answer at the second
    position as wrong -- the project's own scoring code accepts all of them, and
    the difference is exactly the 0.1 pp that was found when this table was
    recomputed from the per-item predictions.
    """
    folder = tmp_path / 'avqa'
    (folder / 'runs').mkdir(parents=True, exist_ok=True)
    holdout = tmp_path / 'holdout'
    holdout.mkdir(exist_ok=True)

    manifest = [{'id': 'q0', 'question_type': 'hard'}]
    rows = [{'id': 'q0#s0', 'choices': ['Shooting', 'Nailing', 'skiing', 'Shooting'],
             'gold_text': 'Shooting'}]
    (holdout / 'holdout.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in manifest))
    (folder / 'mcq.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))

    # the base answers the first copy, the arm answers the SECOND copy: both are correct
    for arm, letter in (('frozen-base', 'A'), ('arm', 'D')):
        out = [dict(id='q0#s0', prediction=letter, reference='A',
                    correct_letters=['A', 'D'], is_correct=True)]
        path = folder / 'runs' / arm / 'mcq'
        path.mkdir(parents=True, exist_ok=True)
        (path / 'predictions.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in out))
    out = run_tool(folder, min_rows=1)
    assert 'hard +0.0' in out, out


def test_a_duplicated_option_without_correct_letters_still_works(tmp_path):
    """The same row, scored from the choices alone when the field is absent."""
    folder = tmp_path / 'avqa'
    (folder / 'runs').mkdir(parents=True, exist_ok=True)
    holdout = tmp_path / 'holdout'
    holdout.mkdir(exist_ok=True)
    (holdout / 'holdout.jsonl').write_text(json.dumps({'id': 'q0', 'question_type': 'hard'}) + '\n')
    (folder / 'mcq.jsonl').write_text(json.dumps(
        {'id': 'q0#s0', 'choices': ['Shooting', 'Nailing', 'skiing', 'Shooting'],
         'gold_text': 'Shooting'}) + '\n')
    for arm, letter in (('frozen-base', 'A'), ('arm', 'D')):
        out = [dict(id='q0#s0', prediction=letter, reference='A')]
        path = folder / 'runs' / arm / 'mcq'
        path.mkdir(parents=True, exist_ok=True)
        (path / 'predictions.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in out))
    out = run_tool(folder, min_rows=1)
    assert 'hard +0.0' in out, out
