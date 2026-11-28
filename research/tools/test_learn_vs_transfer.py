"""Does learning more make an adapter transfer less?

`research/tools/learn_vs_transfer.py` is the tool that runs it, and
`research/p2-pre-declaration-20261129.md` is the pre-declaration that fixes the
reading in advance.  These tests check the tool on data whose answer is known
by construction: the correlation is made negative on purpose, and the reading
has to come out as HELD, and the reading has to change when the arm that
carries it is removed.
"""
import json
import subprocess
import sys
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]
TOOL = REPO / 'research' / 'tools' / 'learn_vs_transfer.py'
ROWS = 100


def build(tmp_path, arms, base_correct=50):
    """A run folder per corpus.

    `arms` maps an arm name to (learned_percent, transferred_percent), each
    being the accuracy difference from the frozen base in points.  The two
    folders hold the same arms with the two different values.

    The base gets half the rows right, so an arm can gain AND lose: with a base
    of zero a negative difference could not be represented at all.
    """
    for folder_name, index in (('avqa', 0), ('mmau', 1)):
        run = tmp_path / folder_name
        (run / 'runs').mkdir(parents=True, exist_ok=True)
        for arm, values in arms.items():
            arm_folder = run / 'runs' / arm / 'mcq'
            arm_folder.mkdir(parents=True, exist_ok=True)
            if arm == 'frozen-base':
                right = base_correct
            else:
                right = base_correct + round(values[index] * ROWS / 100)
            rows = [{'id': f'q{i}', 'reference': 'A', 'prediction': 'A',
                     'is_correct': i < right} for i in range(ROWS)]
            (arm_folder / 'predictions.jsonl').write_text(
                ''.join(json.dumps(r) + '\n' for r in rows))
    return tmp_path


def run_tool(tmp_path):
    result = subprocess.run([sys.executable, '-I', str(TOOL),
                             '--avqa', str(tmp_path / 'avqa'),
                             '--mmau', str(tmp_path / 'mmau')],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_a_strong_negative_correlation_is_reported_as_a_perfect_one(tmp_path):
    """Four conditions that learn more and transfer less.

    With four points the smallest p a permutation test can produce is two over
    four factorial, which is 0.083, so the criterion is unreachable and the
    reading has to say that the sample size is what failed, not the effect.
    """
    arms = {'frozen-base': (0, 0),
            'a': (10, -10), 'b': (8, -8), 'c': (6, -6), 'd': (2, -2)}
    build(tmp_path, arms)
    out = run_tool(tmp_path)
    assert '-1.000' in out, out
    assert 'the criterion was unreachable anyway' in out, out
    assert 'INCONCLUSIVE on the sample size' in out, out


def test_with_enough_conditions_a_strong_negative_correlation_reads_as_held(tmp_path):
    """Six conditions is enough for the criterion to be reachable."""
    arms = {'frozen-base': (0, 0),
            'a': (12, -12), 'b': (10, -10), 'c': (8, -8),
            'd': (6, -6), 'e': (4, -4), 'f': (2, -2)}
    build(tmp_path, arms)
    out = run_tool(tmp_path)
    assert 'HELD -- the more an adapter learns, the less it transfers' in out, out


def test_a_positive_correlation_is_not_held(tmp_path):
    arms = {'frozen-base': (0, 0),
            'a': (10, 10), 'b': (8, 8), 'c': (6, 6), 'd': (2, 2)}
    build(tmp_path, arms)
    out = run_tool(tmp_path)
    assert 'NOT HELD' in out, out


def test_an_independent_pair_is_not_held(tmp_path):
    arms = {'frozen-base': (0, 0),
            'a': (10, -2), 'b': (8, -9), 'c': (6, -1), 'd': (2, -8)}
    build(tmp_path, arms)
    out = run_tool(tmp_path)
    assert 'NOT HELD' in out, out


def test_the_seeds_of_one_condition_are_averaged_first(tmp_path):
    """Two seeds of one condition are one condition, not two points."""
    arms = {'frozen-base': (0, 0),
            'a': (10, -10), 'a-s43': (10, -10),
            'b': (8, -8), 'b-s43': (8, -8),
            'c': (6, -6), 'c-s43': (6, -6),
            'd': (2, -2), 'd-s43': (2, -2)}
    build(tmp_path, arms)
    out = run_tool(tmp_path)
    assert 'by condition' in out, out
    assert '4 conditions' in out, out
    # the per-arm reading counts eight arms, the per-condition reading four
    assert 'n = 8' in out, out


def test_removing_the_arm_that_carries_it_changes_the_reading(tmp_path):
    """The pre-declaration asks for both readings, because one arm can carry the
    correlation by itself."""
    arms = {'frozen-base': (0, 0),
            'a': (10, -10), 'b': (8, -8), 'c': (6, -6),
            'd': (2, -2), 'd-s43': (2, -2)}
    build(tmp_path, arms)
    out = run_tool(tmp_path)
    assert 'without the last-four-layer arm' in out, out
