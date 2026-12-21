#!/bin/bash
# Three-hop questions joined from two-hop questions, with the same final hops asked at two hops and at one.
#   bash run_hop3.sh prepare   login node, seconds: joins pairs of questions that share a hop into three-hop chains (from
#                              VAGUE-Large and the evaluation set), then writes the two-hop and single-hop versions of
#                              the final hops those chains end in
#   bash run_hop3.sh submit    one job per model, each on ONE GPU with a short time limit: the three-hop questions (three
#                              passages, and no passage), the same final hops at two hops, and at one hop
#   bash run_hop3.sh status    answers on disk and jobs in the queue
#   bash run_hop3.sh report    writes eval4/threehop/hop3_report.txt
# Settings: HOP3_MODELS (the nine of config.sh), HOP3_TIME (00:30:00), HOP3_BATCH (6), HOP3_MEM (96G),
# HOP3_PARTITION (the GPU partition of config.sh), HOP3_PER_Y (2 chains at most for one final hop),
# HOP3_SOURCES (the question files that are joined; default: Large and the cleaned evaluation set).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$ROOT/config.sh"
[[ -n "$PY_MODULE" ]] && command -v module >/dev/null 2>&1 && module load "$PY_MODULE"
EV="$ARA_ROOT/eval4"; SCR="$ROOT/scripts"; C="$EV/option_check/items_clean"; TH="$EV/threehop"; LOGS="$ARA_ROOT/logs"
I3="$TH/items_threehop_large.jsonl"; I2="$TH/items_final_hops.jsonl"; I1="$TH/items_final_hops_onehop.jsonl"
A3="$EV/answers_threehop_large"; A2="$EV/answers_final_hops"; A1="$EV/answers_final_hops_onehop"
MODELS="${HOP3_MODELS:-$LOCAL_MODELS}"; TIME="${HOP3_TIME:-00:30:00}"; BATCH="${HOP3_BATCH:-6}"; MEM="${HOP3_MEM:-96G}"; PART="${HOP3_PARTITION:-$GPU_PARTITION}"
die () { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }
mkdir -p "$TH" "$LOGS"
fname () { echo "${1##*/}" | sed 's/[^A-Za-z0-9._-]/_/g'; }
lines () { [[ -f "$1" ]] && wc -l < "$1" || echo 0; }

case "${1:-}" in
    prepare)
        if [[ -n "${HOP3_SOURCES:-}" ]]; then read -r -a SRC <<< "$HOP3_SOURCES"; else SRC=("$ARA_ROOT/large/final/*.jsonl" "$C/*.jsonl"); fi
        $PY "$SCR/make_threehop.py" --items "${SRC[@]}" --out "$I3" --per-y "${HOP3_PER_Y:-2}" || die "could not join the questions"
        echo
        $PY "$SCR/pick_items.py" --items "${SRC[@]}" --ids-from "$I3" --field y_id --out "$I2" || die "could not copy the final hops"
        $PY "$SCR/make_onehop.py" --items "$I2" --out "$I1" | head -3
        echo; echo "next: bash run_hop3.sh submit" ;;
    submit)
        command -v sbatch >/dev/null 2>&1 || die "sbatch not found"
        [[ -s "$I3" && -s "$I2" && -s "$I1" ]] || die "no three-hop questions (bash run_hop3.sh prepare)"
        n=0
        for m in $MODELS; do
            f=$(fname "$m").jsonl
            if [[ $(lines "$A3/$f") -ge $((2 * $(lines "$I3"))) && $(lines "$A2/$f") -ge $(lines "$I2") && $(lines "$A1/$f") -ge $(lines "$I1") ]]; then
                echo "done already: ${m##*/}"; continue; fi
            run="$PY $SCR/pilot_local.py --model $m --batch $BATCH --save-scores"
            id=$(sbatch --parsable --account="$ACCOUNT" --partition="$PART" --gpus-per-node=1 --cpus-per-task=4 --mem="$MEM" \
                --time="$TIME" --job-name="hop3_${m##*/}" --output="$LOGS/hop3_%x_%j.out" --chdir="$ROOT" \
                --wrap="$run --items $I3 --out $A3 --conds pool,closed; $run --items $I2 --out $A2 --conds p12; $run --items $I1 --out $A1 --conds p1; echo HOP3 DONE") \
                || die "sbatch failed for $m"
            echo "submitted hop3_${m##*/}: job $id (1 GPU, $TIME, partition $PART)"; n=$((n + 1))
        done
        echo "$n job(s) submitted. A job that runs out of time keeps its answers: submit again and it continues."
        echo "when they finish: bash run_hop3.sh report" ;;
    status)
        echo "== answers per model: three hops (expected $((2 * $(lines "$I3")))), two hops ($(lines "$I2")), one hop ($(lines "$I1"))"
        for m in $MODELS; do
            f=$(fname "$m").jsonl
            printf '  %-44s %6d %6d %6d\n' "${m##*/}" "$(lines "$A3/$f")" "$(lines "$A2/$f")" "$(lines "$A1/$f")"
        done
        command -v squeue >/dev/null 2>&1 && squeue -u "$USER" -o '%.10i %.40j %.3t %.11M %.11l %R' | grep -E 'JOBID|hop3_' ;;
    report)
        O=""; ls "$A1"/*.jsonl >/dev/null 2>&1 && O="--onehop $A1"
        T=""; ls "$A2"/*.jsonl >/dev/null 2>&1 && T="--items $I2 --answers $A2"
        $PY "$SCR/hop3_report.py" --items3 "$I3" --answers3 "$A3" $T $O --out "$TH/hop3_report.txt" ;;
    *) sed -n 2,13p "$0" ;;
esac
