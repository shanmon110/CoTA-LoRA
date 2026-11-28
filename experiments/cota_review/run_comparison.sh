#!/usr/bin/env bash
# The one training run this project actually still needs: the three-arm comparison.
#
# WHY THIS RUN EXISTS
#
# The source-level review (research/notes-20261128-source-review.md) established that every
# arm this project has trained so far carries `gate_multiplier: 0.0`, so the transport term is
# a provable no-op: the gate has no optimizer state in any of the forty-four checkpoints, and
# the forward is bit-identical whether the transport contrast is computed or skipped.
#
# So the project has measured WHERE TO PUT A LOW-RANK UPDATE, and has never measured the
# transport mechanism.  Nor has it ever run a matched LoRA: `experiments/cota_review/` holds
# configs for eight comparison arms and no results for any of them.
#
# This run trains the three arms that would close that gap:
#
#   lora-r12        the MATCHED LoRA: rank 12, alpha 24, scale 2, the same 36 O projections.
#                   This is the baseline the handoff names explicitly.
#   lora-r8         the PARAMETER-MATCHED control: rank 8, alpha 16, 1,179,648 trainable
#                   parameters against the 1,179,936 of the thirty-six-layer arm this project
#                   already trained.  The difference is exactly the thirty-six gates of eight.
#                   It separates "more parameters" from "the transport term", and it is the
#                   parameter-matched control for cota-qa-live as well, because that arm now
#                   has the same 1,179,936 (see the parameter accounting below).
#   cota-qa-live    the transport arm, in the configuration that makes it NUMERICALLY EFFECTIVE:
#                   gate_multiplier 1, the FP32 transport path, and a 16x gate learning rate.
#                   The FP32 path is not optional: the source's own comment says BF16 autocast
#                   erases any multiplier within 2^-9 of one.
#
# Everything else is held fixed at the AQA protocol that produced the existing arms, so the
# only variables are the adapter.  The data, the model revision, the seeds and the evaluation
# are the ones the existing `AQ-*` arms used.
#
# THE PRE-DECLARED READING (written before the run)
#
# On the corrected baseline (the label-free class-marginal correction of the frozen base, the
# same correction used throughout the analysis):
#
#   (2026-11-29) That correction is defined for a task with a fixed class set -- it re-indexes
#   the option log probabilities onto the emotion axis and subtracts one offset per emotion --
#   and AQA has no class axis at all, every question has its own options.  So the correction has
#   no AQA version.  It turns out not to matter, and that is a measurement rather than an
#   assumption: the ceiling of ANY fixed letter remap, chosen with the gold, is 0.00 pp on every
#   domain of every arm on MMAU, so no label-free correction can gain a single point and the
#   corrected baseline IS the plain one.  `research/tools/three_arm_comparison.py --check-prior`
#   recomputes that ceiling on these arms.
#
#   The contrast the criterion asks for is `cota-qa-live` against `lora-r12`, and the
#   repository's own summary cannot produce it: `aqa.py`'s PAIRS tuple is hardcoded to the `AQ-*`
#   families, so the three new arms each get a contrast against the frozen base but never against
#   each other.  `research/tools/three_arm_comparison.py` computes it, with the audio cluster
#   bootstrap and the pre-declared reading:
#
#       python3 -I research/tools/three_arm_comparison.py --folder "$RUN/mmau" \
#           --arms lora-r12 lora-r8 cota-qa-live --base frozen-base --check-prior \
#           --output "$RUN/summary"
#
#   if cota-qa-live beats lora-r12 by MORE THAN 2 pp, the transport term does something a
#       matched LoRA cannot, and the project has a method contribution to make;
#   if it does not, the transport term buys nothing over a matched LoRA, the transport line is
#       CLOSED, and the paper is the analysis paper it already is.
#
# "No gain" is a legal and useful result.  It is the expected one, and it is recorded as such.
#
# THE PARAMETER ACCOUNTING (checked against the checkpoint, 2026-11-29)
#
#   AQ-all (the historical arm)   1,179,936   of which 288 are the 36 gates of 8
#   lora-r8                        1,179,648   so it matches the historical arm minus the gates
#   lora-r12                       1,769,472
#   cota-qa-live                   1,179,936   the gates, and NO independent C (see below)
#
# cota-qa-live used to carry the independent transport term as well, which made it 1,769,760.
# That had to change: the independent C forces the checkpoint format to version 8, and the
# source only applies `transport_precision` at version 9, so the FP32 path was being silently
# dropped and the arm trained in autocast.  See the note on the adapter below.
#
# So now the arm that is PARAMETER-MATCHED to the historical arm is cota-qa-live itself
# (1,179,936 against 1,179,936 -- the same 36 gates of 8), and lora-r8 is the control without
# the transport term at all (1,179,648, the same number without the gates).
#
#   cota-qa-live - AQ-all    0 parameters    isolates the mechanism alone, against the arm
#                                         this project already trained
#   cota-qa-live - lora-r8   288 parameters  the mechanism alone, against the same-rank control
#   lora-r12 - lora-r8       589,824         the parameter effect, with no mechanism
#
# All three columns have to be reported together, or "the transport term won" reads as "the
# extra parameters won", which is exactly the objection a reviewer would make.
#
# COST: three arms at roughly 0.15-0.22 GPU hours each for training, plus the evaluation.
#
#   nohup bash experiments/cota_review/run_comparison.sh > /root/autodl-fs/CoTA-LoRA/cota-comparison.out 2>&1 &
set -uo pipefail

ROOT="${ROOT:-/root/autodl-fs/CoTA-LoRA}"
PY="${PY:-/root/autodl-tmp/iemocap/swift-ser/venv-5090/bin/python}"
DEPS="${DEPS:-$ROOT/deps}"
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN="${RUN:-$ROOT/cota-comparison-$(date +%Y%m%d-%H%M%S)}"
AQA_RUN="${AQA_RUN:-$ROOT/hearside-aqa-20261125-224035}"
# the working AQA arm configs are the template: same protocol, only the adapter differs
TEMPLATE="${TEMPLATE:-$AQA_RUN/configs/AQ-all.json}"
ARMS="${ARMS:-lora-r12 lora-r8 cota-qa-live}"
ARCHIVE="${RUN%/}-for-claude.tar.gz"

export PYTHONPATH="$SRC:$DEPS${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 ENABLE_AUDIO_OUTPUT=0 TOKENIZERS_PARALLELISM=false
cd "$SRC" || exit 1
mkdir -p "$RUN/logs" "$RUN/configs" || exit 1

log() { echo "[$(date '+%F %T')] $*" | tee -a "$RUN/pilot.log"; }
pack() {
    local code=$?
    log "finished with exit code $code after $((SECONDS / 60)) min; packing the result files"
    ( cd "$RUN" && find . -type f \( -name '*.json' -o -name '*.jsonl' -o -name '*.md' -o -name '*.log' \) \
          -size -40M ! -name 'tokenizer*' ! -name 'vocab.json' ! -path '*/checkpoint-*' -print0 | tar czf "$ARCHIVE" --null -T - ) \
        && echo "ARCHIVE: $ARCHIVE ($(du -h "$ARCHIVE" | cut -f1))" | tee -a "$RUN/pilot.log"
    echo "COTA-COMPARISON EXIT $code" | tee -a "$RUN/pilot.log"
}
trap pack EXIT
stop() { log "STOPPED: $*"; exit 1; }
field() { "$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2"; }

log "run folder: $RUN"
log "source: $SRC at $(git -C "$SRC" rev-parse HEAD 2>/dev/null || echo 'unknown commit')"
log "the pre-declared reading is in the header of this script and in research/notes-20261128-source-review.md"
for path in "$PY" "$TEMPLATE" "$AQA_RUN/train/AQ-all/result.json"; do
    [ -e "$path" ] || stop "missing $path"
done

# The three configs: the template's protocol, with only the adapter replaced.
if [ ! -f "$RUN/configs/lora-r12.json" ]; then
    "$PY" - "$TEMPLATE" "$RUN/configs" "$ARMS" <<'PYEOF' > "$RUN/logs/configs.log" 2>&1 \
        || stop "building the arm configs failed; see logs/configs.log"
import copy, json, pathlib, sys

template = json.loads(pathlib.Path(sys.argv[1]).read_text())
out = pathlib.Path(sys.argv[2])
arms = sys.argv[3].split()

# The adapters.  `gate_multiplier` 1 with the FP32 transport path and a 16x gate learning
# rate is the configuration the source's own comment says is required: under BF16 autocast a
# multiplier within 2^-9 of one is rounded away.
#
# The two LoRA arms carry no transport fields at all: the trainer reads them only under
# `method == 'ta-lora'`, and leaving them out keeps the configs honest about what was trained.
ADAPTERS = {
    'lora-r12': dict(method='lora', adapter=dict(rank=12, alpha=24, last_n=36)),
    'lora-r8': dict(method='lora', adapter=dict(rank=8, alpha=16, last_n=36)),
    # NOTE ON independent_transport_up (2026-11-29).  It was True here, and that was wrong.
    # The source sets the checkpoint format version to 8 when the independent C is present and to
    # 9 when it is not, and `plugin.py::_install` only calls `set_transport_precision` at version 9.
    # So with the independent C the `transport_precision='fp32'` below was SILENTLY DROPPED and
    # the arm trained in autocast -- the exact configuration this arm exists to avoid, because the
    # source's own comment says BF16 autocast erases any multiplier within 2**-9 of one.
    # The independent C is therefore off, which makes the version 9 and the FP32 path live.
    # The cost is 590,112 parameters (the independent C is 2048 x 8 x 36), so this arm now has
    # 1,179,936 trainable parameters -- the same as the historical arm this project already
    # trained, gate for gate.  So lora-r8 is its parameter-matched control (the same number
    # without the gates), and lora-r12 is the parameter-scale control with no mechanism at all.
    # All three are trained and all three are reported, so the reading can separate the
    # mechanism from the parameter count whichever way the numbers come out.
    'cota-qa-live': dict(method='ta-lora', adapter=dict(rank=8, alpha=16, last_n=36,
                                                        gate_init=0.0, gate_multiplier=1.0,
                                                        independent_transport_up=False,
                                                        transport_gate='question_audio',
                                                        transport_precision='fp32',
                                                        transport_gate_lr_multiplier=16,
                                                        transport_queries='text',
                                                        transport_weighting='uniform')),
}

for arm in arms:
    if arm not in ADAPTERS:
        raise SystemExit(f'unknown arm {arm!r}; the three are {sorted(ADAPTERS)}')
    spec = ADAPTERS[arm]
    cfg = copy.deepcopy(template)
    cfg['adapter'] = spec['adapter']
    # the method is chosen on the command line, but the config's method list must allow it
    methods = set(cfg.get('methods', []))
    methods.add(spec['method'])
    cfg['methods'] = sorted(methods)
    out.joinpath(f'{arm}.json').write_text(json.dumps(cfg, indent=2) + '\n')
    print(f'wrote {out / (arm + ".json")}')
PYEOF
    log "configs: $(tr -d '\n' < "$RUN/logs/configs.log" | cut -c1-300)"
fi

# The manifests: the same ones the existing AQA arms used.
TRAIN="${TRAIN:-/root/autodl-tmp/r1-aqa/data/pilot-01/train.jsonl}"
DEV="${DEV:-/root/autodl-tmp/r1-aqa/data/pilot-01/dev.jsonl}"
for path in "$TRAIN" "$DEV"; do
    [ -e "$path" ] || stop "missing $path"
done

for arm in $ARMS; do
    out="$RUN/train/$arm"
    if [ ! -f "$out/result.json" ]; then
        [ -d "$out" ] && mv "$out" "$out.incomplete-$(date +%H%M%S)"   # an interrupted training is kept, not resumed
        started=$SECONDS
        method=$("$PY" -c 'import json, sys; a=json.load(open(sys.argv[1]))["adapter"]; print("ta-lora" if "transport_gate" in a else "lora")' "$RUN/configs/$arm.json")
        "$PY" -m experiments.ms_swift_librispeech.train --config "$RUN/configs/$arm.json" --method "$method" \
            --train "$TRAIN" --dev "$DEV" --output "$out" > "$RUN/logs/train-$arm.log" 2>&1
        code=$?
        if [ ! -f "$out/result.json" ]; then
            log "$arm: training FAILED (exit $code); see logs/train-$arm.log: $(grep -E 'Error|error|Killed' "$RUN/logs/train-$arm.log" | tail -1)"
            continue
        fi
        log "$arm trained ($method) in $(((SECONDS - started) / 60)) min; best step $(field "$out/result.json" best_step)"
    else
        log "$arm is already trained"
    fi
done

# What moved, and whether the gate was stepped at all.  This is the check that says whether
# the transport term was actually live in the run.
for arm in $ARMS; do
    [ -f "$RUN/train/$arm/result.json" ] || continue
    "$PY" research/tools/gate_optimizer_state.py "$RUN" > "$RUN/logs/gate-state-$arm.log" 2>&1
    log "$arm gate state: $(grep -E "gate w/ state" "$RUN/logs/gate-state-$arm.log" | tail -1)"
    "$PY" research/tools/checkpoint_audit.py --runs "$RUN" --arms "$arm" > "$RUN/logs/audit-$arm.log" 2>&1 \
        || log "$arm audit failed; see logs/audit-$arm.log"
done

# The gate must not be numerically inert in the checkpoint that is actually scored.
# The checkpoint selection takes the FIRST maximal development score, so a flat dev curve
# would select an early checkpoint whose gate has barely moved -- which would silently
# recreate the very situation this run exists to escape.  So it is checked explicitly.
"$PY" - "$RUN" "$ARMS" <<'PYEOF' > "$RUN/logs/gate-live.log" 2>&1 || true
import json, pathlib, sys

run = pathlib.Path(sys.argv[1])
arms = sys.argv[2].split()
try:
    import torch
    from safetensors.torch import load_file
except ImportError:
    print('torch or safetensors is unavailable; the gate-live check was not run')
    raise SystemExit(0)

for arm in arms:
    result = run / 'train' / arm / 'result.json'
    if not result.exists():
        continue
    best = json.loads(result.read_text())['best_checkpoint']
    path = pathlib.Path(best) / 'adapter_model.safetensors'
    if not path.exists():
        print(f'{arm}: no adapter_model.safetensors in {best}')
        continue
    tensors = load_file(str(path))
    gates = {k: v for k, v in tensors.items() if k.endswith('.gate')}
    if not gates:
        print(f'{arm}: this is not a TA arm; it has no gate')
        continue
    largest = max(float(v.float().abs().max()) for v in gates.values())
    nonzero = sum(1 for v in gates.values() if torch.count_nonzero(v))
    live = nonzero > 0
    print(f'{arm}: {nonzero}/{len(gates)} gates non-zero, largest |gate| = {largest:.3e} '
          f'-> the transport term is {"LIVE" if live else "INERT in this checkpoint"}')
    if not live:
        print(f'{arm}: WARNING the selected checkpoint has a numerically zero gate, so this arm '
              f'measures the same thing the historical arms measured.')
PYEOF
log "gate liveness of the scored checkpoints:"; grep -E "gates non-zero|WARNING" "$RUN/logs/gate-live.log" | tee -a "$RUN/pilot.log"


# ------------------------------------------------------------------ score the arms on the same MMAU test
# The existing `AQ-*` arms were scored on MMAU Test-mini.  The three new arms are scored on the
# SAME manifests with the same code, so the comparison is like for like -- but in a NEW folder.
# The historical run folder is never written to: its manifest digests and its summary stay
# exactly as they are.  The new folder copies the manifests and the manifest digest file, and
# the frozen base's answers are carried over by reference so that the summary can contrast
# against it.
if [ -f "$AQA_RUN/mmau/aqa.json" ]; then
    MM="$RUN/mmau"
    if [ ! -d "$MM" ]; then
        mkdir -p "$MM/runs"
        cp "$AQA_RUN/mmau/aqa.json" "$MM/aqa.json"
        for task in mcq text; do
            [ -e "$AQA_RUN/mmau/$task.jsonl" ] && cp "$AQA_RUN/mmau/$task.jsonl" "$MM/$task.jsonl"
        done
        # the frozen base's answers are copied in, so the summary's contrasts are complete
        for task in mcq text; do
            [ -d "$AQA_RUN/mmau/runs/frozen-base/$task" ] && cp -r "$AQA_RUN/mmau/runs/frozen-base" "$MM/runs/frozen-base"
        done
        log "the scoring folder is $MM; the historical $AQA_RUN/mmau is read only"
    fi
    # Does the transport term change what the model says?  The same rows are scored twice with
    # the same adapter: once with the term live, and once with the multiplier at zero, which
    # switches off exactly the transport term and nothing else.  A term that is present but
    # inert is a result to report, not a bug to hide.
    if [ -f "$RUN/train/cota-qa-live/result.json" ]; then
        "$PY" research/tools/transport_effect.py \
            --config "$RUN/configs/cota-qa-live.json" \
            --checkpoint "$(field "$RUN/train/cota-qa-live/result.json" best_checkpoint)" \
            --manifest "$MM/mcq.jsonl" --limit 64 > "$RUN/logs/transport-effect.log" 2>&1 \
            && log "transport effect: $(grep -E 'accuracy with|letter changed' "$RUN/logs/transport-effect.log" | tr '\n' ' ')" \
            || log "the transport effect check failed; see logs/transport-effect.log: $(tail -1 "$RUN/logs/transport-effect.log")"
    fi

    for arm in $ARMS; do
        [ -f "$RUN/train/$arm/result.json" ] || continue
        method=$("$PY" -c 'import json, sys; a=json.load(open(sys.argv[1]))["adapter"]; print("ta-lora" if "transport_gate" in a else "lora")' "$RUN/configs/$arm.json")
        started=$SECONDS
        "$PY" -m experiments.hearside_pilot.aqa run --folder "$MM" \
            --model-config "$RUN/configs/$arm.json" --method "$method" \
            --checkpoint "$(field "$RUN/train/$arm/result.json" best_checkpoint)" --arm "$arm" \
            > "$RUN/logs/score-$arm.log" 2>&1
        code=$?
        log "$arm on MMAU (exit $code, $(((SECONDS - started) / 60)) min)"
        [ "$code" -eq 0 ] || log "$arm could not be scored on MMAU; see logs/score-$arm.log: $(tail -1 "$RUN/logs/score-$arm.log")"
    done
    # The summary has to FAIL the run when it fails.  It used to only log the failure, so a
    # run whose summary step had crashed still finished with exit 0 -- the same silent
    # failure the Q6 analysis had.  And the summary file's existence is checked, because a
    # "finished" summary that wrote nothing is not a result.
    "$PY" -m experiments.hearside_pilot.aqa summarize --folder "$MM" --output "$RUN/summary" \
        > "$RUN/logs/summary.log" 2>&1 \
        || stop "the summary failed; see logs/summary.log: $(tail -1 "$RUN/logs/summary.log")"

    [ -f "$RUN/summary/aqa.md" ] || stop "the summary produced no aqa.md; see logs/summary.log"
    log "summary written to $RUN/summary/aqa.md"
else
    log "the MMAU folder is not at $AQA_RUN/mmau; the arms are trained but not scored"
fi

log "done"
