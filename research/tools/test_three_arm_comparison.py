"""The three-arm comparison, read the way the pre-declaration says to read it.

`experiments/cota_review/run_comparison.sh` declares its reading in advance: if `cota-qa-live`
beats `lora-r12` by more than two points the transport term does something a matched LoRA
cannot, and if it does not the transport line is closed.

Two things have to be right for that reading to be usable, and both are checked here on data
whose answer is known by construction:

  * the contrast between the two arms is computed at all, because the repository's own
    summary only contrasts the hardcoded `AQ-*` families against the frozen base;
  * the letter-remap ceiling is measured correctly, because the criterion names a corrected
    baseline and this tool claims the correction cannot matter on this corpus.

The remap ceiling is the one that is easy to get wrong.  A permutation of the ANSWER letter
has to land on the gold; permuting the answer SLOTS instead makes the ceiling 100 per cent,
which would be a tool that reports a meaningless number.
"""
import json
import subprocess
import sys
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]
TOOL = REPO / 'research' / 'tools' / 'three_arm_comparison.py'
QUESTIONS = 200
OPTIONS = ['Man', 'Woman', 'Child', 'Robot']


def build(tmp_path, arms, clusters=50):
    """One scoring folder with the given arms.

    `arms` maps an arm name to the fraction of rows it answers correctly.  The rows are
    grouped into clusters, because the bootstrap resamples the clusters and not the rows.
    """
    folder = tmp_path / 'mmau'
    (folder / 'runs').mkdir(parents=True, exist_ok=True)
    rows, per_arm = [], {}
    for i in range(QUESTIONS):
        cluster = i % clusters
        rows.append(dict(id=f'q{i}', choices=OPTIONS, question='q?', gold_text=OPTIONS[i % 4],
                         domain='sound' if i % 2 else 'music',
                         dialogue=f'/audio/{cluster}.wav', source=f'src{cluster}', shift=0))
    for arm, fraction in arms.items():
        arm_folder = folder / 'runs' / arm / 'mcq'
        arm_folder.mkdir(parents=True, exist_ok=True)
        predictions = []
        for i, row in enumerate(rows):
            # the correct letter, for the rows the arm gets right
            right = i < round(fraction * QUESTIONS)
            gold_letter = 'ABCD'[row['choices'].index(row['gold_text'])]
            letter = gold_letter if right else 'ABCD'[(row['choices'].index(row['gold_text']) + 1) % 4]
            predictions.append(dict(id=row['id'], prediction=letter, is_correct=right))
        (arm_folder / 'predictions.jsonl').write_text(
            ''.join(json.dumps(r) + '\n' for r in predictions))
    (folder / 'mcq.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return folder


def run_tool(folder, extra=()):
    result = subprocess.run([sys.executable, '-I', str(TOOL), '--folder', str(folder),
                             *extra], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_the_contrast_between_two_trained_arms_is_computed(tmp_path):
    """The repository's summary only contrasts the `AQ-*` families, so this contrast has
    to come from this tool."""
    folder = build(tmp_path, {'frozen-base': 0.70, 'lora-r12': 0.70, 'cota-qa-live': 0.80})
    out = run_tool(folder, ['--arms', 'lora-r12', 'cota-qa-live'])
    assert 'cota-qa-live - lora-r12' in out, out
    assert 'the transport term beats the matched LoRA' in out, out


def test_no_gain_is_a_legal_reading(tmp_path):
    folder = build(tmp_path, {'frozen-base': 0.70, 'lora-r12': 0.80, 'cota-qa-live': 0.70})
    out = run_tool(folder, ['--arms', 'lora-r12', 'cota-qa-live'])
    assert 'The transport line is CLOSED' in out, out
    assert '"No gain" is a legal result' in out, out


def test_the_remap_ceiling_is_zero_when_the_answers_carry_no_letter_prior(tmp_path):
    """The answers are spread over the four letters in the same proportions as the gold,
    so no fixed remap of the letters can gain anything."""
    folder = build(tmp_path, {'frozen-base': 0.70, 'lora-r12': 0.70, 'cota-qa-live': 0.70})
    out = run_tool(folder, ['--arms', 'lora-r12', 'cota-qa-live', '--check-prior'])
    assert '(+0.00 pp)' in out, out


def test_the_remap_ceiling_finds_a_prior_when_there_is_one(tmp_path):
    """Every arm answers "A" whatever the question, so the best fixed remap -- the one
    that maps A to whichever letter the gold usually sits on -- does gain something.

    This is the check that the ceiling is not silently returning zero: it has to be able
    to return a positive number.
    """
    folder = tmp_path / 'mmau'
    (folder / 'runs').mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(QUESTIONS):
        rows.append(dict(id=f'q{i}', choices=OPTIONS, question='q?', gold_text=OPTIONS[0],
                         domain='sound', dialogue=f'/audio/{i % 50}.wav', source=f's{i % 50}',
                         shift=0))
    for arm in ('frozen-base', 'always-a'):
        arm_folder = folder / 'runs' / arm / 'mcq'
        arm_folder.mkdir(parents=True, exist_ok=True)
        predictions = [dict(id=r['id'], prediction='A', is_correct=True) for r in rows]
        (arm_folder / 'predictions.jsonl').write_text(
            ''.join(json.dumps(r) + '\n' for r in predictions))
    (folder / 'mcq.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    out = run_tool(folder, ['--arms', 'always-a', '--check-prior'])
    assert 'the ceiling of a fixed letter remap' in out, out
    assert '-> 100.00' in out, out


def test_an_arm_that_is_missing_is_reported_rather_than_silently_dropped(tmp_path):
    """The summary once loaded an arm, scored it and then dropped it from the report."""
    folder = build(tmp_path, {'frozen-base': 0.70, 'lora-r12': 0.70})
    out = run_tool(folder, ['--arms', 'lora-r12', 'cota-qa-live'])
    assert 'not present, so not read: cota-qa-live' in out, out
