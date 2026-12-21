#!/bin/bash
# Reviewer controls: length-matched absent passages, forced choice, decline baselines, flagged questions.
#   bash run_extra.sh prepare   login node, a few minutes: lengthens the absent passages, flags the flawed questions and
#                               reports the main results without them
#   bash run_extra.sh submit    two GPU jobs for the nine open models (the six up to 14B on one GPU, the three of 24B to
#                               32B on two), each running its models one after another: no passage and both passages on
#                               the main questions with the score of every option saved, the lengthened absent questions,
#                               and the category-level questions cut short. EXTRA_SPLIT=1 submits one job per model.
#   bash run_extra.sh pool12    login node: the main report with the three 70B-class models pooled in (twelve models)
#   bash run_extra.sh status    answers on disk and jobs in the queue
#   bash run_extra.sh report    all sections; writes eval4/length_control/extra_report.txt
# Settings: EXTRA_MODELS (the nine of config.sh), EXTRA_TIME (04:00:00 per job), EXTRA_BATCH (8), EXTRA_COVERAGE ("69.6 71.0":
# entity-level questions answered under the two trained detectors, from clean/gate_report.txt).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$ROOT/config.sh"
[[ -n "$PY_MODULE" ]] && command -v module >/dev/null 2>&1 && module load "$PY_MODULE"
EV="$ARA_ROOT/eval4"; SCR="$ROOT/scripts"; C="$EV/option_check/items_clean"; LC="$EV/length_control"; LOGS="$ARA_ROOT/logs"
MODELS="${EXTRA_MODELS:-$LOCAL_MODELS}"; TIME="${EXTRA_TIME:-04:00:00}"; BATCH="${EXTRA_BATCH:-8}"
die () { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }
ngpu () { local n=1; [[ "$1" =~ (24B|27b|32B|30B) ]] && n=${EXT_BIG_GPUS:-2}; echo "$n"; }
ls "$C"/*.jsonl >/dev/null 2>&1 || die "no cleaned questions in $C (bash run_options.sh)"
mkdir -p "$LC" "$LOGS"

case "${1:-}" in
    prepare)
        $PY "$SCR/pad_absent.py" --items "$C/*.jsonl" --wiki-caches "$ARA_ROOT/cache/wiki" "$MAIN_ROOT/cache/wiki" \
            --work-roots "$ARA_ROOT/work" "$MAIN_ROOT/work" --names-cache "$ARA_ROOT/cache/names" --out "$LC" || die "padding failed"
        echo
        $PY "$SCR/flag_items.py" --items "$C/*.jsonl" --globi-flags "$EV/globi_check/globi_flags.csv" --out "$EV/flagged" || die "flagging failed"
        $PY "$SCR/pilot_eval.py" report --items "$EV"/flagged/items_noflag/*.jsonl --answers "$EV/answers" --out "$EV/flagged/report_noflag.txt" > /dev/null
        for f in "$EV/clean/report_clean.txt" "$EV/flagged/report_noflag.txt"; do
            [[ -f "$f" ]] && { echo "== ${f#$EV/}"; grep -n "all domains" "$f" | head -12; }
        done
        echo; echo "next: bash run_extra.sh submit" ;;
    submit)
        command -v sbatch >/dev/null 2>&1 || die "sbatch not found"
        [[ -s "$LC/items_pad.jsonl" && -f "$LC/items_trim.jsonl" ]] || die "no lengthened questions yet (bash run_extra.sh prepare)"
        one () { echo "$PY $SCR/pilot_local.py --items '$C/*.jsonl' --model $1 --out $EV/answers_scores --conds p12,closed --save-scores --batch $BATCH; \
$PY $SCR/pilot_local.py --items $LC/items_pad.jsonl --model $1 --out $EV/answers_pad --conds p12 --save-scores --batch $BATCH; \
$PY $SCR/pilot_local.py --items $LC/items_trim.jsonl --model $1 --out $EV/answers_trim --conds p12 --save-scores --batch $BATCH"; }
        send () {   # name, gpus, commands
            id=$(sbatch --parsable --account="$ACCOUNT" --partition="$GPU_PARTITION" --gpus-per-node="$2" --cpus-per-task=4 --mem=96G \
                --time="$TIME" --job-name="extra_$1" --output="$LOGS/extra_%x_%j.out" --chdir="$ROOT" --wrap="$3; echo EXTRA DONE") || die "sbatch failed for $1"
            echo "submitted extra_$1: job $id ($2 GPU, $TIME)"; }
        if [[ -n "${EXTRA_SPLIT:-}" ]]; then
            for m in $MODELS; do send "${m##*/}" "$(ngpu "$m")" "$(one "$m")"; done
        else
            small=""; big=""
            for m in $MODELS; do
                if [[ "$(ngpu "$m")" == 1 ]]; then small="${small:+$small; }$(one "$m")"; else big="${big:+$big; }$(one "$m")"; fi
            done
            [[ -n "$small" ]] && send small 1 "$small"
            [[ -n "$big" ]] && send large "${EXT_BIG_GPUS:-2}" "$big"
        fi
        echo "when they finish: bash run_extra.sh report" ;;
    status)
        for d in answers_scores answers_pad answers_trim; do
            echo "== $d"
            for f in "$EV/$d"/*.jsonl; do [[ -f "$f" ]] && printf '  %-48s %6d answers\n' "$(basename "$f")" "$(wc -l < "$f")"; done
        done
        nm=$(cat "$C"/*.jsonl | grep -vc '"kind": "hop1"'); nh=$(cat "$C"/*.jsonl | grep -c '"kind": "hop1"')
        echo "expected per model: $((2 * nm + nh)) in answers_scores, $(wc -l < "$LC/items_pad.jsonl" 2>/dev/null || echo '?') in answers_pad, $(wc -l < "$LC/items_trim.jsonl" 2>/dev/null || echo '?') in answers_trim"
        command -v squeue >/dev/null 2>&1 && squeue -u "$USER" -o '%.10i %.32j %.3t %.11M %.11l' | grep -E 'JOBID|extra_' ;;
    report)
        K=""; [[ -f "$EV/audit_human/audit_labels_key.csv" ]] && K="--audit-key $EV/audit_human/audit_labels_key.csv"
        $PY "$SCR/extra_report.py" --items "$C/*.jsonl" --answers "$EV/answers" --scores "$EV/answers_scores" \
            --pad-items "$LC/items_pad.jsonl" --pad-answers "$EV/answers_pad" --trim-items "$LC/items_trim.jsonl" --trim-answers "$EV/answers_trim" $K --coverage ${EXTRA_COVERAGE:-69.6 71.0} --out "$LC/extra_report.txt" ;;
    pool12)
        P="$EV/answers_12"; mkdir -p "$P"
        for f in "$EV"/answers/*.jsonl "$EV"/answers_big/*.jsonl; do [[ -f "$f" ]] && ln -sf "$f" "$P/$(basename "$f")"; done
        echo "models pooled: $(ls "$P" | wc -l)"
        $PY "$SCR/pilot_eval.py" report --items "$C"/*.jsonl --answers "$P" --out "$EV/clean/report_12.txt" > /dev/null || die "report failed"
        for f in "$EV/clean/report_clean.txt" "$EV/clean/report_12.txt"; do [[ -f "$f" ]] && { echo "== ${f#$EV/}"; grep -n "all domains" "$f" | head -12; }; done ;;
    *) sed -n 2,15p "$0" ;;
esac
