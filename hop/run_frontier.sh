#!/bin/bash
# Three closed-model runs: Claude Opus 5.5 as the search agent, and the single-hop questions for Claude Opus 5.5
# and Claude Haiku 5.5. Every request goes to the Claude API with the key in ~/.vague_keys, read inside the command and
# never printed. Expected cost: about $25 to $45 for the agent and $10 to $20 for the single-hop batches.
#
#   bash run_frontier.sh check    login node, free: the single-hop questions exist, and the Opus agent will get exactly
#                                 the questions the open-model agents answered
#   bash run_frontier.sh test     one CPU job, about $1 to $2: 12 agent questions with Opus, and 60 single-hop questions
#                                 (two conditions each) with both models; the log ends with the projected costs
#   bash run_frontier.sh submit   the single-hop batches for both models (half price; refuses above FR_ONEHOP_CAP) and
#                                 one CPU job for the Opus agent (stops starting questions above FR_AGENT_CAP dollars)
#   bash run_frontier.sh status   batch progress and agent questions answered
#   bash run_frontier.sh fetch    downloads the finished single-hop batches
#   bash run_frontier.sh report   eval4/agent/agent_report.txt (all agents, Opus included) and
#                                 eval4/onehop/hop_report_frontier.txt (frontier cells, single hop, single against two hops)
# Every step resumes. Settings: FR_AGENT_CAP (50), FR_ONEHOP_CAP (25), FR_AGENT_TIME (08:00:00),
# FR_ONEHOP_MODELS ("claude-opus-5-5 claude-haiku-5-5").
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$ROOT/config.sh"
[[ -n "$PY_MODULE" ]] && command -v module >/dev/null 2>&1 && module load "$PY_MODULE"
EV="$ARA_ROOT/eval4"; LOGS="$ARA_ROOT/logs"; SCR="$ROOT/scripts"; mkdir -p "$LOGS"
C="$EV/option_check/items_clean"; OHI="$EV/onehop/items_onehop.jsonl"; OHT="$EV/api_onehop_test"; OHB="$EV/api_onehop"
KEYS="${PILOT_KEYS:-$HOME/.vague_keys}"
AGENT_MODEL="claude-opus-5-5"
OH_MODELS="${FR_ONEHOP_MODELS:-claude-opus-5-5 claude-haiku-5-5}"
ACAP="${FR_AGENT_CAP:-50}"; OCAP="${FR_ONEHOP_CAP:-25}"; ATIME="${FR_AGENT_TIME:-08:00:00}"
log () { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }
die () { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }
need_keys () { [[ -r "$KEYS" ]] || die "$KEYS not found"; grep -q "ANTHROPIC_API_KEY" "$KEYS" || die "$KEYS has no ANTHROPIC_API_KEY line"; }
need_onehop () { [[ -s "$OHI" ]] || die "no single-hop questions at $OHI (bash run_hops.sh prepare)"; }
OH="$PY $SCR/api_onehop.py"
run_here () { ( set +x; source "$KEYS"; $OH "$@" ); }
AGENT_ENV="AGENT_API_MODEL=$AGENT_MODEL AGENT_EFFORT=low AGENT_PER_CELL=50 AGENT_STEPS=8"
CACHES="$ARA_ROOT/cache/wiki"; [[ -d "$MAIN_ROOT/cache/wiki" ]] && CACHES="$CACHES $MAIN_ROOT/cache/wiki"

case "${1:-}" in
    check)
        need_onehop
        echo "single-hop questions: $(wc -l < "$OHI") in $OHI, asked twice each (with the bridge's passage, with no passage)"
        $PY "$SCR/agent_select_check.py" --items "$EV/items_*.jsonl" --work-roots "$ARA_ROOT/work" "$MAIN_ROOT/work" \
            --agent "$EV/agent" || die "the agent selection does not match; nothing submitted"
        echo
        echo "Check the API credit before spending: platform.claude.com/settings/billing (expected total \$35 to \$65)."
        echo "next: bash run_frontier.sh test" ;;
    test)
        need_keys; need_onehop; command -v sbatch >/dev/null 2>&1 || die "sbatch not found"
        env $AGENT_ENV bash "$ROOT/run_agent.sh" test || die "could not submit the agent test"
        cmd="set +x; source $KEYS; $OH test --items $OHI --models $OH_MODELS --out $OHT --test-main 60; echo ONEHOP TEST DONE"
        id=$(sbatch --parsable --account="$ACCOUNT" --partition="$PARTITION" --cpus-per-task=2 --mem=8G --time=02:00:00 \
            --job-name=onehop_api_test --output="$LOGS/onehop_api_test_%j.out" --chdir="$ROOT" --wrap="$cmd") || die "sbatch failed"
        log "submitted the single-hop test: job $id"
        echo "when both finish, read the end of each log:"
        echo "  the agent test log named above: 'per question: \$X' (times 562 is the full agent run)"
        echo "  tail -n 12 $LOGS/onehop_api_test_$id.out   (projected Batch cost of the single-hop run)" ;;
    submit)
        need_keys; need_onehop; command -v sbatch >/dev/null 2>&1 || die "sbatch not found"
        [[ -d "$OHT" ]] || die "no single-hop test answers yet (bash run_frontier.sh test)"
        run_here submit --items "$OHI" --models $OH_MODELS --out "$OHB" --test-answers "$OHT" --cap "$OCAP" \
            || die "single-hop batches not submitted (the projection is above FR_ONEHOP_CAP=$OCAP, or an error above)"
        env $AGENT_ENV AGENT_CAP="$ACAP" AGENT_TIME="$ATIME" bash "$ROOT/run_agent.sh" api || die "could not submit the agent"
        echo "next: bash run_frontier.sh status (batches finish within 24 hours; the agent takes a few hours)" ;;
    status)
        if [[ -s "$OHB/batches.json" ]]; then need_keys; run_here status --out "$OHB"; else echo "no single-hop batches submitted yet"; fi
        f="$EV/agent/$AGENT_MODEL.jsonl"
        echo "agent, $AGENT_MODEL: $([[ -f "$f" ]] && wc -l < "$f" || echo 0) of 562 questions answered"
        ls -t "$LOGS"/agent_api_*.out 2>/dev/null | head -1 | xargs -r tail -n 2
        command -v squeue >/dev/null 2>&1 && squeue -u "$USER" -o "%.10i %.20j %.3t %.11M %.11l" | grep -E "JOBID|agent_|onehop" ;;
    fetch)
        need_keys; [[ -s "$OHB/batches.json" ]] || die "no single-hop batches submitted yet"
        run_here fetch --items "$OHI" --out "$OHB"
        for f in "$OHB"/answers/*.jsonl; do [[ -e "$f" ]] && printf '  %-40s %6d answers (expected %d)\n' "${f##*/}" "$(wc -l < "$f")" "$((2 * $(wc -l < "$OHI")))"; done ;;
    report)
        ls "$EV"/agent/*.jsonl >/dev/null 2>&1 && bash "$ROOT/run_agent.sh" report && log "agents: $EV/agent/agent_report.txt"
        ls "$OHB"/answers/*.jsonl >/dev/null 2>&1 || die "no single-hop answers fetched yet (bash run_frontier.sh fetch)"
        $PY "$SCR/hop_report.py" --items "$C/*.jsonl" --answers "$EV/api_batch/answers" --onehop "$OHB/answers" \
            --out "$EV/onehop/hop_report_frontier.txt" > /dev/null && log "single hop: $EV/onehop/hop_report_frontier.txt"
        echo
        echo "to read them:"
        echo "  grep -A 12 '=== $AGENT_MODEL' $EV/agent/agent_report.txt"
        echo "  sed -n '/=== 4/,\$p' $EV/onehop/hop_report_frontier.txt" ;;
    *) sed -n 2,17p "$0" ;;
esac
