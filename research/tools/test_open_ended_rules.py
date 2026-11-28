"""The open-ended generation readings and the formatting artifacts in them.

`research/tools/open_ended_rules.py` is the tool that runs it.  These tests check
the tool on data whose answer is known by construction.
"""
import json
import subprocess
import sys
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]
TOOL = REPO / 'research' / 'tools' / 'open_ended_rules.py'


def build(tmp_path, arms):
    """A run folder.

    `arms` maps an arm name to the list of (prediction, reference) pairs.
    """
    run = tmp_path / 'run'
    (run / 'runs').mkdir(parents=True)
    for arm, pairs in arms.items():
        folder = run / 'runs' / arm / 'text'
        folder.mkdir(parents=True)
        lines = [{'id': f'q{i}', 'prediction': p, 'reference': r}
                 for i, (p, r) in enumerate(pairs)]
        (folder / 'predictions.jsonl').write_text(''.join(json.dumps(l) + '\n' for l in lines))
    return run


def run_tool(run):
    result = subprocess.run([sys.executable, '-I', str(TOOL), '--run', str(run)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout


def arm_line(out, arm):
    lines = [l for l in out.splitlines()
             if l.startswith(arm + ' ') and 'bulleted' not in l]
    assert lines, out
    return lines[0]


def test_a_bullet_makes_the_strict_rule_penalise_the_arm(tmp_path):
    """The arm answers right but prefixes a bullet on a quarter of the rows.

    Under the strict rule the bulleted answers are wrong, so the arm scores 75;
    under the stripped rule they are right, so the arm scores 100.  The base
    answers all four rows correctly either way.
    """
    base = [('horn', 'horn')] * 4
    arm = [('- horn', 'horn'), ('horn', 'horn'), ('horn', 'horn'), ('horn', 'horn')]
    run = build(tmp_path, {'frozen-base': base, 'arm': arm})
    out = run_tool(run)
    line = arm_line(out, 'arm')
    assert '25.0%' in line, line          # the bullet appears on a quarter of the rows
    assert '75.00' in line and '100.00' in line, line


def test_the_stripped_rule_removes_the_penalty(tmp_path):
    """Under the strict rule the arm is 25 points below the base; under the
    stripped rule the difference is gone, because the arm was right all along."""
    base = [('horn', 'horn')] * 4
    arm = [('- horn', 'horn'), ('horn', 'horn'), ('horn', 'horn'), ('horn', 'horn')]
    run = build(tmp_path, {'frozen-base': base, 'arm': arm})
    out = run_tool(run)
    assert '-25.00' in out, out        # the strict rule penalises the bullet
    assert '+0.00' in out, out         # the stripped rule does not


def test_the_prefix_rule_would_have_hidden_a_wrong_answer(tmp_path):
    """The prefix rule is the lenient one: a prediction that merely CONTAINS the
    gold text counts as right, so it misses an answer that says more than it should."""
    run = build(tmp_path, {'frozen-base': [('horn', 'horn')],
                           'arm': [('the horn is loud', 'horn')]})
    out = run_tool(run)
    line = arm_line(out, 'arm')
    assert '100.00' in line, line          # strict and stripped both say wrong
    # but the prefix rule says right, which is why all three rules have to be reported
    assert '100.00' in out, out
