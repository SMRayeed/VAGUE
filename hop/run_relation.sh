#!/bin/bash
# Mention or relation? On entity-level items the passages name the answer. Do models depend on the relation being
# stated, or do they pick the named option? Labels come from sheets (per passage: stated, reversed, other, mention).
#
# v33 fix: in the sheets and model prompts of v30 to v32 the relation sentences were cut to one letter ("X [c] Y").
#   bash run_relation.sh fix        writes every sheet again (same rows and ids) with the relations spelled out, and
#                                   sets aside the model labels made with the cut sentences
# More labeled items:
#   bash run_relation.sh make2      a second sheet of REL_N2 (150) new entity-level items: every GloBI item left, 60 from
#                                   PrimeKG, the rest from the other domains (audit_relation_b2.csv), and a fifth of
#                                   its rows as audit_relation_b2_second.csv for a second annotator
#   bash run_relation.sh labeler    a model labels the audited items with the annotators' rules (CPU job; REL_MODEL,
#                                   default gpt-6.2-sol; stops at REL_CAP dollars, default 1). REL_ALL=1 labels every
#                                   entity-level item instead (set REL_CAP to what you can spend)
#   bash run_relation.sh score      rows labeled twice; each model labeler against the sheets; how often relations are
#                                   stated, by domain and weighted to all entity-level items
#   bash run_relation.sh split      model precision on entity-level items, relation stated against not stated, from the
#                                   sheets; REL_LABELER="<name>" adds the same split with a model labeler's labels
# Earlier steps: quick (first look from the first audit), make (the first 100-item sheet), globi (GloBI direction check).
# Filled sheets go in eval4/audit/relation/filled/ (every .csv there is read).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$ROOT/config.sh"
[[ -n "$PY_MODULE" ]] && command -v module >/dev/null 2>&1 && module load "$PY_MODULE"
EV="$ARA_ROOT/eval4"; LOGS="$ARA_ROOT/logs"; SCR="$ROOT/scripts"; R="$EV/audit/relation"
KEYS="${PILOT_KEYS:-$HOME/.vague_keys}"
mkdir -p "$LOGS" "$R/filled"
log () { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }
die () { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }
ls "$EV"/items_*.jsonl >/dev/null 2>&1 || die "no items in $EV"
FILLED=$(ls "$R"/filled/*.csv 2>/dev/null | tr '\n' ' ')
API=""; [[ -d "$EV/api_batch/answers" ]] && API="--api-answers $EV/api_batch/answers"
GW=""; for d in "$ARA_ROOT/work/globi" "$MAIN_ROOT/work/globi"; do [[ -z "$GW" && -f "$d/edges.csv" ]] && GW="$d"; done

case "${1:-}" in
    make)
        $PY "$SCR/relation_audit.py" make --items "$EV/items_*.jsonl" --labels-key "$EV/audit/audit_labels_key.csv" \
            --out "$R" --n "${REL_N:-100}" ;;
    fix)
        $PY "$SCR/relation_audit.py" fix --items "$EV/items_*.jsonl" --out "$R" ;;
    make2)
        $PY "$SCR/relation_audit.py" make --items "$EV/items_*.jsonl" --labels-key "$EV/audit/audit_labels_key.csv" \
            --out "$R" --n "${REL_N2:-150}" --batch 2 --quota "${REL_QUOTA:-globi=999,primekg=60}" --second 0.2 ;;
    labeler)
        command -v sbatch >/dev/null 2>&1 || die "sbatch not found"
        [[ -r "$KEYS" ]] || die "$KEYS not found"
        M="${REL_MODEL:-gpt-6.2-sol}"; AUD="--audited-only"; [[ -n "${REL_ALL:-}" ]] && AUD=""
        cmd="set +x; source $KEYS; $PY $SCR/relation_audit.py classify --items '$EV/items_*.jsonl' --out $R --model $M $AUD --max-cost ${REL_CAP:-1}; echo LABELER DONE"
        id=$(sbatch --parsable --account="$ACCOUNT" --partition="$PARTITION" --cpus-per-task=4 --mem=8G --time=03:00:00 \
            --job-name=rel_labeler --output="$LOGS/rel_labeler_%j.out" --chdir="$ROOT" --wrap="$cmd") || die "sbatch failed"
        log "submitted the labeler $M (${AUD:-all entity-level items}): job $id. Log: $LOGS/rel_labeler_$id.out (ends with the cost)" ;;
    score)
        [[ -n "$FILLED" ]] || log "no filled sheets in $R/filled yet"
        $PY "$SCR/relation_audit.py" score --dir "$R" --items "$EV/items_*.jsonl" --filled $FILLED | tee "$R/score.txt" ;;
    split)
        LAB=""; [[ -n "${REL_LABELER:-}" ]] && LAB="--labeler ${REL_LABELER}"
        $PY "$SCR/relation_audit.py" split --items "$EV/items_*.jsonl" --dir "$R" --filled $FILLED --answers "$EV/answers" \
            $API $LAB --out "$R/split.txt" ;;
    quick)
        RES=$(ls "$EV"/audit/filled/*resolve*.csv 2>/dev/null | tr '\n' ' ')
        [[ -n "$RES" ]] || die "no filled resolve sheets in $EV/audit/filled"
        $PY "$SCR/relation_audit.py" quick --items "$EV/items_*.jsonl" --labels-key "$EV/audit/audit_labels_key.csv" \
            --resolve $RES --answers "$EV/answers" $API --out "$R/quick.txt" ;;
    globi)
        [[ -n "$GW" ]] || die "no GloBI work folder (edges.csv) under \$ARA_ROOT/work or \$MAIN_ROOT/work"
        REL=""; [[ -f "$R/relation_model.jsonl" ]] && REL="--relation $R/relation_model.jsonl"
        $PY "$SCR/globi_direction.py" --items "$EV/items_*.jsonl" --work "$GW" --out "$EV/globi_check" \
            --answers "$EV/answers" $REL
        for f in report_nojudge.txt globi_check/report_clean.txt; do
            [[ -f "$EV/$f" ]] && { echo "== $f"; grep -n "all domains" "$EV/$f" | head -12; }
        done ;;
    *) sed -n '2,20p' "$0" ;;
esac
