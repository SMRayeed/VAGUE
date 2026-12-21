#!/bin/bash
# Every report of the paper on the cleaned questions: no model is run, login node, a few minutes.
#   bash run_clean.sh     writes eval4/clean/*.txt and one file to upload: eval4/clean_reports.tgz
# Needs eval4/option_check/items_clean/ (bash run_options.sh). A step whose inputs are missing is skipped and named.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$ROOT/config.sh"
[[ -n "$PY_MODULE" ]] && command -v module >/dev/null 2>&1 && module load "$PY_MODULE"
EV="$ARA_ROOT/eval4"; SCR="$ROOT/scripts"; C="$EV/option_check/items_clean"; O="$EV/clean"; DET="$ARA_ROOT/detect"; R="$EV/audit/relation"
ls "$C"/*.jsonl >/dev/null 2>&1 || { echo "STOP: no cleaned questions in $C (bash run_options.sh)" >&2; exit 1; }
mkdir -p "$O"
step () { local name="$1"; shift; printf '%-34s' "$name"; if "$@" > "$O/$name.log" 2>&1; then echo ok; else echo "FAILED (see $O/$name.log)"; fi; }
skip () { printf '%-34s%s\n' "$1" "skipped: $2"; }

step stats            $PY "$SCR/clean_stats.py" --items "$C/*.jsonl" --all "$EV/items_*.jsonl" --out "$O/stats.txt"
step report           $PY "$SCR/pilot_eval.py" report --items "$C"/*.jsonl --answers "$EV/answers" --out "$O/report_clean.txt"
NG=$(ls "$C"/*.jsonl | grep -v genepath | tr '\n' ' ')
step report_no_genepath $PY "$SCR/pilot_eval.py" report --items $NG --answers "$EV/answers" --out "$O/report_no_genepath.txt"
step extra_checks     bash -c "$PY '$SCR/extra_checks.py' --items '$C/*.jsonl' --answers '$EV/answers' > '$O/extra_checks.txt'"
if [[ -d "$EV/answers_reason" ]]; then
    step reason       $PY "$SCR/reason_report.py" --items "$C/*.jsonl" --reason "$EV/answers_reason" --answers "$EV/answers" --out "$O/reason_report.txt"
else skip reason "no $EV/answers_reason"; fi
if [[ -d "$EV/api_batch/answers" ]]; then
    step frontier     $PY "$SCR/api_report.py" --items "$C"/*.jsonl --answers "$EV/api_batch/answers" --open-answers "$EV/answers" --out "$O/api_report.txt"
else skip frontier "no $EV/api_batch/answers"; fi
if [[ -d "$EV/answers_big" ]]; then
    step large_models $PY "$SCR/api_report.py" --items "$C"/*.jsonl --answers "$EV/answers_big" --open-answers "$EV/answers" --out "$O/big_report.txt"
else skip large_models "no $EV/answers_big"; fi
if [[ -d "$EV/agent" ]]; then
    step agents       $PY "$SCR/agent_report.py" --items "$C"/*.jsonl --agent "$EV/agent" --out "$O/agent_report.txt"
else skip agents "no $EV/agent"; fi
if [[ -s "$DET/eval.jsonl" && -d "$DET/pred" ]]; then
    step gate         $PY "$SCR/detect_gate.py" --items "$C/*.jsonl" --answers "$EV/answers" --test "$DET/eval.jsonl" --pred "$DET/pred" --out "$O/gate_report.txt"
    A="open=$EV/answers"; [[ -d "$EV/api_batch/answers" ]] && A="$A frontier=$EV/api_batch/answers"; [[ -d "$EV/answers_big" ]] && A="$A large=$EV/answers_big"
    AG=""; [[ -d "$EV/agent" ]] && AG="--agents $EV/agent"
    step gate_more    $PY "$SCR/gate_more.py" --items "$C/*.jsonl" --test "$DET/eval.jsonl" --pred "$DET/pred" --answers $A $AG \
                          --detectors ${GATE_DETECTORS:-trained:disjoint trained[${DETECT_LORA_TAG:-qwen7b-lora}]:disjoint} --out "$O/gate_more.txt"
    ( cd "$DET/pred" && for f in *.jsonl; do head -1 "$f" | $PY -c "import json,sys; d=json.loads(sys.stdin.read()); print(d.get('detector'), d.get('seed', ''), sep='\t')" | sed "s|^|$f\t|"; done ) > "$O/detectors_on_disk.txt" 2>/dev/null
else skip gate "no detector predictions in $DET"; fi
FILLED=$(ls "$R"/filled/*.csv 2>/dev/null | tr '\n' ' ')
if [[ -n "$FILLED" ]]; then
    API=""; [[ -d "$EV/api_batch/answers" ]] && API="--api-answers $EV/api_batch/answers"
    LAB="${REL_LABELER:-$(ls "$R"/relation_model_*.jsonl 2>/dev/null | sed 's|.*/relation_model_||; s|\.jsonl$||' | grep -i 'sol' | tr '\n' ' ')}"
    [[ -n "$LAB" ]] && LAB="--labeler $LAB"
    step relation_split $PY "$SCR/relation_audit.py" split --items "$C/*.jsonl" --dir "$R" --filled $FILLED --answers "$EV/answers" $API $LAB --out "$O/relation_split.txt"
    ls "$R" > "$O/relation_files.txt" 2>/dev/null
else skip relation_split "no filled relation sheets in $R/filled"; fi
[[ -f "$EV/option_check/flags.csv" ]] && cp "$EV/option_check/flags.csv" "$O/flags.csv"
tar czf "$EV/clean_reports.tgz" -C "$EV" clean && echo && echo "upload this file: $EV/clean_reports.tgz ($(du -h "$EV/clean_reports.tgz" | cut -f1))"
