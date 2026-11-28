"""The held-out AVQA arm table.

`research/tools/avqa_arm_table.py` is the tool that runs it.  These tests check
the tool on data whose answer is known by construction.
"""
import json
import subprocess
import sys
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]
TOOL = REPO / 'research' / 'tools' / 'avqa_arm_table.py'


def build(tmp_path, arms):
    """A run folder.

    `arms` maps an arm name to the set of row ids it gets right.  Every arm is
    scored on the same rows, so the comparison against the base is paired.
    """
    run = tmp_path / 'run'
    (run / 'runs').mkdir(parents=True)
    ids = [f'q{i}#s{s}' for i in range(4) for s in range(2)]
    for arm, right in arms.items():
        folder = run / 'runs' / arm / 'mcq'
        folder.mkdir(parents=True)
        lines = []
        for row_id in ids:
            lines.append({'id': row_id, 'reference': 'A', 'prediction': 'A',
                          'is_correct': row_id in right})
        (folder / 'predictions.jsonl').write_text(''.join(json.dumps(l) + '\n' for l in lines))
    return run


def run_tool(run):
    result = subprocess.run([sys.executable, '-I', str(TOOL), '--run', str(run),
                             '--bootstrap', '50'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout


def arm_line(out, arm):
    lines = [l for l in out.splitlines() if l.startswith(arm + ' ') and 'diff' not in l]
    assert lines, out
    return lines[0]


def test_an_arm_that_gets_everything_right_is_plus_100(tmp_path):
    ids = [f'q{i}#s{s}' for i in range(4) for s in range(2)]
    run = build(tmp_path, {'frozen-base': set(), 'arm': set(ids)})
    out = run_tool(run)
    line = arm_line(out, 'arm')
    assert '+100.00' in line, line


def test_an_arm_that_gets_nothing_right_is_minus_100(tmp_path):
    ids = [f'q{i}#s{s}' for i in range(4) for s in range(2)]
    run = build(tmp_path, {'frozen-base': set(ids), 'arm': set()})
    out = run_tool(run)
    line = arm_line(out, 'arm')
    assert '-100.00' in line, line


def test_an_arm_with_no_predictions_is_reported_as_missing(tmp_path):
    run = build(tmp_path, {'frozen-base': set()})
    (run / 'runs' / 'arm').mkdir(parents=True)
    out = run_tool(run)
    assert 'arm' in out and 'no predictions yet' in out, out
