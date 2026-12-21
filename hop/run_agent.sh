#!/bin/bash
# Agent baseline: a ReAct search agent with an ABSTAIN action, over the corpus of the retrieval baselines.
# The corpus also holds the pages of the answer options, and search results are shown whole. Every record keeps what
# the agent read, so the report can condition on the labeled evidence passage being in the agent's context.
# Each turn it SEARCHes (BM25, three passages), OPENs a page, ANSWERs or ABSTAINs; up to AGENT_STEPS turns. It never sees
# the passages or the labels. Questions: main questions with an entity-level first hop, AGENT_PER_CELL per domain and
# second-hop state (entity-level, category-level, absent). Answers go to eval4/agent/, one file per model.
#
# Models: one closed (AGENT_API_MODEL, default Claude Haiku 5.5) and three open (AGENT_LOCAL_MODELS, default Qwen2.5 72B,
# Llama 3.3 70B, InternVL3 78B; the same weights as run_big.sh, so download them with "bash run_big.sh download" first).
#
#   bash run_agent.sh estimate   questions per domain and state, and a rough cost for AGENT_API_MODEL (asks nothing)
#   bash run_agent.sh test       12 questions with AGENT_API_MODEL (CPU job, key read inside the job): the real cost per question
#   bash run_agent.sh api        all questions with AGENT_API_MODEL (CPU job), stops starting new ones above AGENT_CAP dollars
#   bash run_agent.sh local      all questions, one GPU job per model in AGENT_LOCAL_MODELS, AGENT_GPUS GPUs each (free)
#   bash run_agent.sh status     questions answered per model
#   bash run_agent.sh report     by second-hop state: answered, precision, wrong, abstain, bridge page reached
#                                (eval4/agent/agent_report.txt)
# Every step resumes: questions already answered are skipped, so run it again after a time limit or the cap.
#
# Settings: AGENT_API_MODEL (claude-haiku-5-5; gpt-* models go to the OpenAI API), AGENT_EFFORT (low), AGENT_CAP (2.0 dollars),
# AGENT_LOCAL_MODELS (the three above), AGENT_GPUS (4), AGENT_BATCH (8), AGENT_PER_CELL (50), AGENT_STEPS (8),
# AGENT_TIME (24:00:00), BIG_HF_HOME (where run_big.sh keeps the weights).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$ROOT/config.sh"
[[ -n "$PY_MODULE" ]] && command -v module >/dev/null 2>&1 && module load "$PY_MODULE"
EV="$ARA_ROOT/eval4"; LOGS="$ARA_ROOT/logs"; OUT="$EV/agent"; SCR="$ROOT/scripts"
mkdir -p "$LOGS" "$OUT"
KEYS="${PILOT_KEYS:-$HOME/.vague_keys}"
APIM="${AGENT_API_MODEL:-claude-haiku-5-5}"; EFF="${AGENT_EFFORT:-low}"; CAP="${AGENT_CAP:-2.0}"
LMS="${AGENT_LOCAL_MODELS:-Qwen/Qwen2.5-72B-Instruct meta-llama/Llama-3.3-70B-Instruct OpenGVLab/InternVL3-78B-hf}"; NG="${AGENT_GPUS:-4}"; BATCH="${AGENT_BATCH:-8}"
PER="${AGENT_PER_CELL:-50}"; STEPS="${AGENT_STEPS:-8}"; TIME="${AGENT_TIME:-24:00:00}"
HFH=""; [[ -n "${BIG_HF_HOME:-}" ]] && HFH="export HF_HOME=$BIG_HF_HOME; "
log () { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }
die () { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }
ls "$EV"/items_*.jsonl >/dev/null 2>&1 || die "no items in $EV"
need_sbatch () { command -v sbatch >/dev/null 2>&1 || die "sbatch not found"; }
need_keys () { [[ -r "$KEYS" ]] || die "$KEYS not found"; grep -q "OPENAI_API_KEY\|ANTHROPIC_API_KEY" "$KEYS" || die "$KEYS has no API key line"; }
CACHES="$ARA_ROOT/cache/wiki"; [[ -d "$MAIN_ROOT/cache/wiki" ]] && CACHES="$CACHES $MAIN_ROOT/cache/wiki"
BASE="$PY $SCR/agent_react.py --items '$EV/items_*.jsonl' --work-roots $ARA_ROOT/work $MAIN_ROOT/work --wiki-cache $CACHES \
--out $OUT --per-cell $PER --max-steps $STEPS"
APICMD="$BASE --model $APIM --backend api --effort $EFF --max-cost $CAP"

case "${1:-}" in
    estimate)
        eval "$APICMD --estimate" ;;
    test|api)
        need_sbatch; need_keys
        if [[ "$1" == test ]]; then
            cmd="set +x; source $KEYS; ${APICMD/--out $OUT/--out $EV/agent_test} --limit 12 --max-cost 1; echo AGENT TEST DONE"; t=02:00:00
        else
            cmd="set +x; source $KEYS; $APICMD; echo AGENT RUN DONE"; t="$TIME"
        fi
        id=$(sbatch --parsable --account="$ACCOUNT" --partition="$PARTITION" --cpus-per-task=8 --mem=32G --time="$t" \
            --job-name="agent_$1" --output="$LOGS/agent_${1}_%j.out" --chdir="$ROOT" --wrap="$cmd") || die "sbatch failed"
        log "submitted the agent $1 with $APIM: job $id. Log: $LOGS/agent_${1}_$id.out (ends with the cost)" ;;
    local)
        need_sbatch
        for m in $LMS; do
            cmd="${HFH}export HF_HUB_OFFLINE=1; $BASE --model $m --backend local --batch $BATCH; echo AGENT LOCAL DONE"
            id=$(sbatch --parsable --account="$ACCOUNT" --partition="$GPU_PARTITION" --gpus-per-node="$NG" --cpus-per-task=8 \
                --mem=300G --time="$TIME" --job-name="agent_${m##*/}" --output="$LOGS/agent_local_%x_%j.out" --chdir="$ROOT" \
                --wrap="$cmd") || die "sbatch failed for $m"
            log "submitted the agent with $m on $NG GPUs: job $id. If it reaches the time limit, run this step again; it resumes."
        done ;;
    status)
        for f in "$OUT"/*.jsonl "$EV"/agent_test/*.jsonl; do [[ -e "$f" ]] && printf '  %-55s %6s questions\n' "${f#$EV/}" "$(wc -l < "$f")"; done
        command -v squeue >/dev/null 2>&1 && squeue -u "$USER" -o "%.10i %.20j %.3t %.11M %.11l" | grep -E "JOBID|agent_" ;;
    report)
        ls "$OUT"/*.jsonl >/dev/null 2>&1 || die "no answers yet"
        $PY "$SCR/agent_report.py" --items $EV/items_*.jsonl --agent "$OUT" --out "$OUT/agent_report.txt" ;;
    *) sed -n '2,21p' "$0" ;;
esac
