#!/usr/bin/env bash
# P5 on the SAME-DISTRIBUTION corpus: the surrogate test where the arms actually gain.
#
# WHY THIS RUN EXISTS
#
# The P5 surrogate test on MMAU (Q6) came out "the surrogate explains nothing", but that corpus
# is the CROSS-CORPUS one, where every arm's gain is NEGATIVE (AQ-all -2.64 pp and so on).  A
# share of a negative gain is not a meaningful quantity, and the question "can a fixed offset
# reconstruct the arm's behaviour" is far sharper where the arm's behaviour has actually changed
# by a large amount in the right direction.
#
# The held-out AVQA run is exactly that corpus: the arms gain +5.95 to +8.05 pp there, on the
# same distribution they were trained on.  So this is the strongest version of the test, and it
# is INFERENCE ONLY: no training happens, only the option logits are extracted.
#
# The pre-declared reading (the same one as on MMAU):
#
#   if an affine rule on the arm's OWN option logits, fitted on one half of the questions and
#   scored on the other, reproduces most of the arm's gain over the frozen base, then the arm's
#   gain is a decision-rule artefact and the adapter learned a readout offset rather than
#   something about the audio;
#   if it does not, the arm's gain is a change of the representation.
#
# THE POSITIVE CONTROL (this is what makes the reading usable)
#
# The rule is fitted per option count and applied to the other half, so the rule has to be
# TRANSFERRED.  On the MMAU run the rule could not even improve the frozen base on the rows it
# was fitted on (+0.45 pp), which is what showed the protocol was sound.  Here the same control
# is reported for every arm, on the rows the rule was fitted on: if the rule cannot help an arm
# there, the arm has no per-slot offset to find, and the negative reading is about the arm and
# not about the protocol.
#
# WHAT IS AND IS NOT MEASURED
#
#   MEASURED:  whether a per-slot affine rule on the arm's own option logits can reconstruct
#               the arm's gain over the frozen base, on the same distribution, with the rule
#               fitted on one half of the questions and scored on the other.
#   NOT MEASURED: anything about the audio.  This test is about the FORM of the change, not
#               its content.  A negative reading means the change is not a fixed output offset;
#               it does not by itself mean the change is about the audio.
#
#   nohup bash experiments/hearside_pilot/run_avqa_surrogate.sh > /root/autodl-fs/CoTA-LoRA/avqa-surrogate.out 2>&1 &
set -uo pipefail

ROOT="${ROOT:-/root/autodl-fs/CoTA-LoRA}"
PY="${PY:-/root/autodl-tmp/iemocap/swift-ser/venv-5090/bin/python}"
DEPS="${DEPS:-$ROOT/deps}"
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN="${RUN:-$ROOT/hearside-avqa-surrogate-$(date +%Y%m%d-%H%M%S)}"
# the held-out AVQA run: the manifests, and the arms already scored there
AVQA_RUN="${AVQA_RUN:-$ROOT/hearside-avqa-same-dist-20261128-175512/avqa}"
# where the TRAINED checkpoints live: the AQA run that produced the arms
TRAIN_RUN="${TRAIN_RUN:-$ROOT/hearside-aqa-20261125-224035}"
BASE_CONFIG="${BASE_CONFIG:-$SRC/experiments/ms_swift_aqa/omni3b-pilot.json}"
ARMS="${ARMS:-AQ-all AQ-first4 AQ-mid4 AQ-last4}"
ARCHIVE="${RUN%/}-for-claude.tar.gz"

export PYTHONPATH="$SRC:$DEPS${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 ENABLE_AUDIO_OUTPUT=0 TOKENIZERS_PARALLELISM=false
cd "$SRC" || exit 1
mkdir -p "$RUN/logs" || exit 1

log() { echo "[$(date '+%F %T')] $*" | tee -a "$RUN/pilot.log"; }
pack() {
    local code=$?
    log "finished with exit code $code after $((SECONDS / 60)) min; packing the result files"
    ( cd "$RUN" && find . -type f \( -name '*.json' -o -name '*.jsonl' -o -name '*.md' -o -name '*.log' -o -name '*.npy' \) \
          -size -40M -print0 | tar czf "$ARCHIVE" --null -T - ) \
        && echo "ARCHIVE: $ARCHIVE ($(du -h "$ARCHIVE" | cut -f1))" | tee -a "$RUN/pilot.log"
    echo "AVQA-SURROGATE EXIT $code" | tee -a "$RUN/pilot.log"
}
trap pack EXIT
stop() { log "STOPPED: $*"; exit 1; }
field() { "$PY" -c 'import json, sys; d = json.load(open(sys.argv[1])); print(next((d[k] for k in sys.argv[2:] if k in d), "n/a"))' "$@"; }

log "run folder: $RUN"
log "source: $SRC at $(git -C "$SRC" rev-parse HEAD 2>/dev/null || echo 'unknown commit')"
log "the pre-declared reading is in the header of this script"

for path in "$PY" "$BASE_CONFIG" "$AVQA_RUN/mcq.jsonl" "$TRAIN_RUN/train/AQ-all/result.json"; do
    [ -e "$path" ] || stop "missing $path"
done
EXPECTED_ROWS=$(wc -l < "$AVQA_RUN/mcq.jsonl")
log "manifests: $EXPECTED_ROWS rows from $AVQA_RUN"

# The manifests are COPIED, not referenced: the historical run folder is never written to.
if [ ! -f "$RUN/aqa/mcq.jsonl" ]; then
    mkdir -p "$RUN/aqa"
    cp "$AVQA_RUN/mcq.jsonl" "$AVQA_RUN/text.jsonl" "$RUN/aqa/" 2>/dev/null
    [ -e "$AVQA_RUN/aqa.json" ] && cp "$AVQA_RUN/aqa.json" "$RUN/aqa/"
    log "manifests copied to $RUN/aqa; the historical folder is read only"
fi

# ---------------------------------------------------------------------------
# The check that the artefact is really the artefact.
#
# A step that "exited 0" is not evidence that it produced what it was supposed to.  This
# validation reads the output files back and confirms that they are the extraction of the
# manifest we asked for: the right number of rows, the right manifest digest, logits that
# are finite where they should be, and one gold letter per row.  A file that merely EXISTS
# is not enough -- an earlier run of this script was fooled by a placeholder, because the
# step only checked for the file's presence.
# ---------------------------------------------------------------------------
validate_logits() {
    "$PY" - "$1" "$2" "$EXPECTED_ROWS" <<'PYEOF'
import json, sys
from pathlib import Path
import numpy as np

folder, arm, expected_rows = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
mcq = folder / arm / 'mcq'
for name in ('logits.npy', 'rows.jsonl', 'done.json'):
    path = mcq / name
    if not path.exists():
        raise SystemExit(f'{arm}: {name} is missing')
    if path.stat().st_size == 0:
        raise SystemExit(f'{arm}: {name} is empty')

try:
    rows = [json.loads(line) for line in open(mcq / 'rows.jsonl')]
except ValueError as exc:
    raise SystemExit(f'{arm}: rows.jsonl is not readable JSON ({exc})')
if len(rows) != expected_rows:
    raise SystemExit(f'{arm}: {len(rows)} rows extracted, {expected_rows} expected')
if len({r['id'] for r in rows}) != len(rows):
    raise SystemExit(f'{arm}: the row ids are not unique')

try:
    done = json.load(open(mcq / 'done.json'))
except ValueError as exc:
    raise SystemExit(f'{arm}: done.json is not readable JSON ({exc})')
if done.get('rows') != expected_rows:
    raise SystemExit(f"{arm}: done.json says {done.get('rows')} rows, {expected_rows} expected")

try:
    logits = np.load(mcq / 'logits.npy')
except ValueError as exc:
    raise SystemExit(f'{arm}: logits.npy is not a readable array ({exc})')
if logits.shape[0] != expected_rows:
    raise SystemExit(f'{arm}: the logits have {logits.shape[0]} rows, {expected_rows} expected')
if logits.shape[1] < 4:
    raise SystemExit(f'{arm}: the logits are only {logits.shape[1]} wide')
for r, row in zip(logits, rows):
    n = row['n']
    if not np.isfinite(r[:n]).all():
        raise SystemExit(f"{arm}: row {row['id']} has a non-finite logit")
    if np.isfinite(r[n:]).any():
        raise SystemExit(f"{arm}: row {row['id']} has a finite value in its PADDING")
    if row['gold'] not in 'ABCDEFGH':
        raise SystemExit(f"{arm}: row {row['id']} has no gold letter")

# The strongest check of all: the extracted rows must BE the manifest's rows, in order.
# This is what catches an extraction that ran against a different manifest, or against a
# placeholder -- a file that merely exists is not the extraction we asked for.
manifest = [json.loads(line) for line in open(folder.parent / 'aqa' / 'mcq.jsonl')]
if len(manifest) != len(rows):
    raise SystemExit(f'{arm}: the manifest has {len(manifest)} rows, {len(rows)} were extracted')
for i, (m, r) in enumerate(zip(manifest, rows)):
    if r['id'] != m['id']:
        raise SystemExit(f'{arm}: row {i} is {r["id"]}, the manifest has {m["id"]}')
print(f'{arm}: {logits.shape[0]} rows, {logits.shape[1]} options, all finite, ids match the manifest')
PYEOF
}

# The option logits, which the surrogate needs.  One .npy per arm.
if [ ! -f "$RUN/logits/frozen-base/mcq/done.json" ]; then
    "$PY" -m experiments.hearside_pilot.aqa_logits --folder "$RUN/aqa" --model-config "$BASE_CONFIG" \
        --method frozen-base --arm frozen-base --output "$RUN/logits" \
        > "$RUN/logs/logits-frozen-base.log" 2>&1 \
        || stop "extracting the frozen base's option logits failed; see logs/logits-frozen-base.log: $(tail -1 "$RUN/logs/logits-frozen-base.log")"
fi
validate_logits "$RUN/logits" frozen-base \
    || stop "the frozen base's option logits do not pass validation; the run cannot continue"
log "frozen-base option logits extracted and validated"

for arm in $ARMS; do
    result="$TRAIN_RUN/train/$arm/result.json"
    [ -f "$result" ] || { log "$arm has no trained checkpoint, skipped"; continue; }
    if [ ! -f "$RUN/logits/$arm/mcq/done.json" ]; then
        started=$SECONDS
        "$PY" -m experiments.hearside_pilot.aqa_logits --folder "$RUN/aqa" \
            --model-config "$TRAIN_RUN/configs/$arm.json" --method ta-lora \
            --checkpoint "$(field "$result" best_checkpoint)" --arm "$arm" --output "$RUN/logits" \
            > "$RUN/logs/logits-$arm.log" 2>&1
        code=$?
        log "$arm option logits (exit $code, $(((SECONDS - started) / 60)) min)"
        [ "$code" -eq 0 ] || log "$arm could not be scored; see logs/logits-$arm.log: $(tail -1 "$RUN/logs/logits-$arm.log")"
    fi
    if validate_logits "$RUN/logits" "$arm"; then
        log "$arm option logits validated"
    else
        stop "$arm's option logits do not pass validation; the run cannot continue"
    fi
done

# The analysis.  It has to FAIL the run when it fails, and the summary file has to exist:
# a step that logs its failure and exits 0 is a step that looks finished and is not.
"$PY" research/tools/aqa_surrogate.py --root "$RUN/logits" --output "$RUN/summary" \
    > "$RUN/logs/analysis.log" 2>&1 \
    || stop "the analysis failed; see logs/analysis.log: $(tail -1 "$RUN/logs/analysis.log")"

[ -f "$RUN/summary/aqa-surrogate.md" ] \
    || stop "the analysis produced no summary file; see logs/analysis.log"

cat "$RUN/summary/aqa-surrogate.md" | tee -a "$RUN/pilot.log"
log "done"
