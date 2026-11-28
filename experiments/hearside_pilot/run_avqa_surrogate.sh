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
log "manifests: $(wc -l < "$AVQA_RUN/mcq.jsonl") rows from $AVQA_RUN"

# The manifests are COPIED, not referenced: the historical run folder is never written to.
if [ ! -f "$RUN/aqa/mcq.jsonl" ]; then
    mkdir -p "$RUN/aqa"
    cp "$AVQA_RUN/mcq.jsonl" "$AVQA_RUN/text.jsonl" "$RUN/aqa/" 2>/dev/null
    [ -e "$AVQA_RUN/aqa.json" ] && cp "$AVQA_RUN/aqa.json" "$RUN/aqa/"
    log "manifests copied to $RUN/aqa; the historical folder is read only"
fi

# The option logits, which the surrogate needs.  One .npy per arm.
if [ ! -f "$RUN/logits/frozen-base/mcq/done.json" ]; then
    "$PY" -m experiments.hearside_pilot.aqa_logits --folder "$RUN/aqa" --model-config "$BASE_CONFIG" \
        --method frozen-base --arm frozen-base --output "$RUN/logits" \
        > "$RUN/logs/logits-frozen-base.log" 2>&1 \
        || stop "extracting the frozen base's option logits failed; see logs/logits-frozen-base.log: $(tail -1 "$RUN/logs/logits-frozen-base.log")"
    log "frozen-base option logits extracted"
fi

for arm in $ARMS; do
    result="$TRAIN_RUN/train/$arm/result.json"
    [ -f "$result" ] || { log "$arm has no trained checkpoint, skipped"; continue; }
    [ -f "$RUN/logits/$arm/mcq/done.json" ] && { log "$arm already extracted"; continue; }
    started=$SECONDS
    "$PY" -m experiments.hearside_pilot.aqa_logits --folder "$RUN/aqa" \
        --model-config "$TRAIN_RUN/configs/$arm.json" --method ta-lora \
        --checkpoint "$(field "$result" best_checkpoint)" --arm "$arm" --output "$RUN/logits" \
        > "$RUN/logs/logits-$arm.log" 2>&1
    code=$?
    log "$arm option logits (exit $code, $(((SECONDS - started) / 60)) min)"
    [ "$code" -eq 0 ] || log "$arm could not be scored; see logs/logits-$arm.log: $(tail -1 "$RUN/logs/logits-$arm.log")"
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
