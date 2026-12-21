#!/bin/bash
# The nine cells with intervals, and the single-hop control.
#   bash run_hops.sh cells     login node, about a minute, no GPU: the nine-cell table with intervals from the answers
#                              already on disk (sections 1 to 3 of the report)
#   bash run_hops.sh prepare   login node, seconds: writes the single-hop version of every main question
#   bash run_hops.sh submit    one job per model, each on ONE GPU with a short time limit so it backfills: the single-hop
#                              questions with the second passage and with no passage. Models that are done are skipped.
#   bash run_hops.sh status    answers on disk and jobs in the queue
#   bash run_hops.sh report    all five sections; writes eval4/onehop/hop_report.txt
# Settings: HOPS_MODELS (the nine of config.sh), HOPS_TIME (00:30:00), HOPS_BATCH (8), HOPS_MEM (96G).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$ROOT/config.sh"
[[ -n "$PY_MODULE" ]] && command -v module >/dev/null 2>&1 && module load "$PY_MODULE"
EV="$ARA_ROOT/eval4"; SCR="$ROOT/scripts"; C="$EV/option_check/items_clean"; OH="$EV/onehop"; ANS="$EV/answers_onehop"; LOGS="$ARA_ROOT/logs"
MODELS="${HOPS_MODELS:-$LOCAL_MODELS}"; TIME="${HOPS_TIME:-00:30:00}"; BATCH="${HOPS_BATCH:-8}"; MEM="${HOPS_MEM:-96G}"
die () { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }
ls "$C"/*.jsonl >/dev/null 2>&1 || die "no cleaned questions in $C (bash run_options.sh)"
mkdir -p "$OH" "$LOGS"
fname () { echo "${1##*/}" | sed 's/[^A-Za-z0-9._-]/_/g'; }
expected () { echo $((2 * $(wc -l < "$OH/items_onehop.jsonl"))); }

case "${1:-}" in
    cells)
        $PY "$SCR/hop_report.py" --items "$C/*.jsonl" --answers "$EV/answers" --out "$OH/cells_report.txt" ;;
    prepare)
        $PY "$SCR/make_onehop.py" --items "$C/*.jsonl" --out "$OH/items_onehop.jsonl" || die "could not write the single-hop questions"
        echo; echo "next: bash run_hops.sh submit" ;;
    submit)
        command -v sbatch >/dev/null 2>&1 || die "sbatch not found"
        [[ -s "$OH/items_onehop.jsonl" ]] || die "no single-hop questions yet (bash run_hops.sh prepare)"
        want=$(expected); n=0
        for m in $MODELS; do
            f="$ANS/$(fname "$m").jsonl"
            if [[ -f "$f" && $(wc -l < "$f") -ge $want ]]; then echo "done already: ${m##*/}"; continue; fi
            id=$(sbatch --parsable --account="$ACCOUNT" --partition="$GPU_PARTITION" --gpus-per-node=1 --cpus-per-task=4 --mem="$MEM" \
                --time="$TIME" --job-name="hops_${m##*/}" --output="$LOGS/hops_%x_%j.out" --chdir="$ROOT" \
                --wrap="$PY $SCR/pilot_local.py --items $OH/items_onehop.jsonl --model $m --out $ANS --conds p1,closed --save-scores --batch $BATCH; echo HOPS DONE") \
                || die "sbatch failed for $m"
            echo "submitted hops_${m##*/}: job $id (1 GPU, $TIME)"; n=$((n + 1))
        done
        echo "$n job(s) submitted. A job that runs out of time keeps its answers: submit again and it continues."
        echo "when they finish: bash run_hops.sh report" ;;
    status)
        want="?"; [[ -s "$OH/items_onehop.jsonl" ]] && want=$(expected)
        echo "== single-hop answers (expected per model: $want)"
        for m in $MODELS; do
            f="$ANS/$(fname "$m").jsonl"; k=0; [[ -f "$f" ]] && k=$(wc -l < "$f")
            printf '  %-44s %6d  %s\n' "${m##*/}" "$k" "$([[ "$k" == "$want" ]] && echo done || echo -)"
        done
        command -v squeue >/dev/null 2>&1 && squeue -u "$USER" -o '%.10i %.40j %.3t %.11M %.11l %R' | grep -E 'JOBID|hops_' ;;
    report)
        O=""; ls "$ANS"/*.jsonl >/dev/null 2>&1 && O="--onehop $ANS"
        $PY "$SCR/hop_report.py" --items "$C/*.jsonl" --answers "$EV/answers" $O --out "$OH/hop_report.txt" ;;
    *) sed -n 2,11p "$0" ;;
esac
