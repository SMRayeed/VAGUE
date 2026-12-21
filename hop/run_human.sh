#!/bin/bash
# Human audit: about 120 main questions for two people, on the sheets and rules of the model audit.
#
#   bash run_human.sh make    writes eval4/audit_human/: audit_resolve.csv (fill first, blind), audit_labels.csv (fill
#                             second) and audit_labels_key.csv (the pipeline's labels and answers: organizer only)
#   bash run_human.sh score   when the filled sheets are in eval4/audit_human/filled/ (resolve_<code>.csv and
#                             labels_<code>.csv per person): agreement with the labels and between the two people,
#                             what people answer from the passages alone by question type, and agreement with the
#                             model auditors on shared rows
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$ROOT/config.sh"
[[ -n "$PY_MODULE" ]] && command -v module >/dev/null 2>&1 && module load "$PY_MODULE"
EV="$ARA_ROOT/eval4"; SCR="$ROOT/scripts"; H="$EV/audit_human"
case "${1:-}" in
    make)
        [[ -f "$H/audit_labels_key.csv" ]] && { echo "STOP: $H already holds a sheet; move it away to make a new one" >&2; exit 1; }
        $PY "$SCR/human_audit.py" make --items "$EV/items_*.jsonl" --first-key "$EV/audit/audit_labels_key.csv" \
            --relation-key "$EV/audit/relation/audit_relation_key.csv" --out "$H" --n "${HUMAN_N:-120}" ;;
    score)
        RES=$(ls "$H"/filled/*resolve*.csv 2>/dev/null | tr '\n' ' '); LAB=$(ls "$H"/filled/*labels*.csv 2>/dev/null | tr '\n' ' ')
        [[ -n "$RES$LAB" ]] || { echo "STOP: no filled sheets in $H/filled" >&2; exit 1; }
        [[ -n "$LAB" ]] && $PY "$SCR/make_audit.py" score --dir "$H" --filled $LAB --resolve $RES | tee "$H/score_labels.txt"
        [[ -n "$RES" ]] && $PY "$SCR/human_audit.py" summary --dir "$H" --resolve $RES --model-dir "$EV/audit" ;;
    *) sed -n '2,10p' "$0" ;;
esac
