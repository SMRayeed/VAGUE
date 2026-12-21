#!/bin/bash
# Closed models through the OpenAI API and the Claude API; model names starting with claude- go to Anthropic. The key is read from ~/.vague_keys inside the job, never printed.
#
#   bash run_api.sh test      a priced test (about $2): 60 main and 12 first-hop questions, every job, standard prices;
#                             one CPU job; its log ends with the measured tokens, the test cost and the projected full cost
#   bash run_api.sh cost      the same tables again from the test answers
#   bash run_api.sh submit    the full run in Batch (half price): core and open-ended at low effort, both passages at high
#                             effort; refuses if the projection is above API_CAP dollars
#   bash run_api.sh status    progress of each batch (they finish within 24 hours)
#   bash run_api.sh fetch     downloads finished batches into eval4/api_batch/answers/
#   bash run_api.sh report    closed models beside the open models: headline drop, knowledge control, absent against
#                             category, by domain, first hop, reasoning tokens (eval4/api_batch/api_report.txt)
#   bash run_api.sh judge     the open-ended judge (JUDGE_MODEL, one GPU job) on the low-effort answers, as for the
#                             open models; then: bash run_api.sh full
#   bash run_api.sh full      the paper's full report (pilot_eval.py) on the low-effort answers, with the judge's verdicts
#                             if they exist (eval4/api_batch/report_full_low.txt)
#
# Settings: API_MODELS (default "gpt-6.2-sol gpt-6-luna"), API_HIGH (default "high"; several allowed, e.g. "high xhigh max";
# API_HIGH="" runs no reasoning job), API_OPEN (1; 0 leaves out the open-ended job),
# API_LOW (default low), API_CAP (default 55), API_REASON_N (0 = all main questions). The test resumes: answers already
# on disk are not asked again, so adding a model or an effort asks only the new requests.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$ROOT/config.sh"
[[ -n "$PY_MODULE" ]] && command -v module >/dev/null 2>&1 && module load "$PY_MODULE"
EV="$ARA_ROOT/eval4"; LOGS="$ARA_ROOT/logs"; mkdir -p "$LOGS"
MODELS="${API_MODELS:-gpt-6.2-sol gpt-6-luna}"; CAP="${API_CAP:-55}"; RN="${API_REASON_N:-0}"
LOW="${API_LOW:-low}"; HIGH="${API_HIGH-high}"             # several efforts allowed ("high xhigh max"); API_HIGH="" skips the reasoning job
EFF="--low $LOW --high $HIGH"
[[ "${API_OPEN:-1}" == 0 ]] && EFF="$EFF --no-open"                 # API_OPEN=0 leaves out the open-ended job
PROXY="${API_PROXY:+--proxy $API_PROXY}"                  # e.g. API_PROXY="gpt-6.2-astra=gpt-6.2-sol"
KEYS="${PILOT_KEYS:-$HOME/.vague_keys}"
log () { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }
die () { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }
if [[ "${1:-}" =~ ^(test|cost|submit|status|fetch)$ ]]; then
    [[ -r "$KEYS" ]] || die "$KEYS not found; it must export OPENAI_API_KEY and/or ANTHROPIC_API_KEY"
    grep -q "OPENAI_API_KEY\|ANTHROPIC_API_KEY" "$KEYS" || die "$KEYS has no OPENAI_API_KEY or ANTHROPIC_API_KEY line"
fi
ls "$EV"/items_*.jsonl >/dev/null 2>&1 || die "no items in $EV"
API="$PY $ROOT/scripts/api_run.py"
ITEMS="--items $EV/items_*.jsonl"
run_here () { ( set +x; source "$KEYS"; $API "$@" ); }
case "${1:-}" in
    test)
        cmd="set +x; source $KEYS; $API test $ITEMS --models $MODELS --out $EV/api_test --reason-n $RN $EFF; echo API TEST DONE"
        id=$(sbatch --parsable --account="$ACCOUNT" --partition="$PARTITION" --cpus-per-task=2 --mem=8G --time=02:00:00 \
            --job-name=api_test --output="$LOGS/api_test_%j.out" --chdir="$ROOT" --wrap="$cmd") || die "sbatch failed"
        log "submitted api_test: job $id. When done: tail -40 $LOGS/api_test_$id.out" ;;
    cost)   run_here cost $ITEMS --answers "$EV/api_test" --reason-n "$RN" $EFF $PROXY ;;
    submit) run_here submit $ITEMS --models $MODELS --out "$EV/api_batch" --test-answers "$EV/api_test" --cap "$CAP" --reason-n "$RN" $EFF $PROXY ;;
    status) run_here status --out "$EV/api_batch" ;;
    fetch)  run_here fetch $ITEMS --out "$EV/api_batch" ;;
    report)
        $PY "$ROOT/scripts/api_report.py" $ITEMS --answers "$EV/api_batch/answers" --open-answers "$EV/answers" \
            --out "$EV/api_batch/api_report.txt" ;;
    judge)
        LOWD="$EV/api_batch/low"; mkdir -p "$LOWD"; rm -f "$LOWD"/*.jsonl
        $PY - "$EV/api_batch/answers" "$LOWD" <<'PYEOF'
import glob, json, os, sys
# low-effort answers only; a refusal, a cut-off answer or a multiple-choice reply with no letter is left out as missing
for p in glob.glob(os.path.join(sys.argv[1], "*@low.jsonl")):
    rows = [json.loads(l) for l in open(p, encoding="utf-8")]
    keep = [r for r in rows if r.get("status", "completed") == "completed" and (r["cond"].startswith("open_") or r.get("pick"))]
    with open(os.path.join(sys.argv[2], os.path.basename(p)), "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in keep)
    print(f"{os.path.basename(p)}: {len(keep):,} of {len(rows):,} answers kept")
PYEOF
        ls "$LOWD"/*.jsonl >/dev/null 2>&1 || die "no low-effort answers fetched yet"
        ng=1; [[ "$JUDGE_MODEL" =~ (24B|27b|32B|30B) ]] && ng=${EXT_BIG_GPUS:-2}
        id=$(sbatch --parsable --account="$ACCOUNT" --partition="$GPU_PARTITION" --gpus-per-node=$ng --cpus-per-task=4 \
            --mem=96G --time="${JUDGE_TIME:-04:00:00}" --job-name=api_judge --output="$LOGS/api_judge_%j.out" --chdir="$ROOT" \
            --wrap="$PY $ROOT/scripts/pilot_judge.py --items $EV/items_*.jsonl --answers $LOWD --model $JUDGE_MODEL --out $EV/api_batch/judged") \
            || die "sbatch failed for the judge"
        log "submitted the judge ($JUDGE_MODEL): job $id. When it finishes: bash run_api.sh full" ;;
    full)
        LOWD="$EV/api_batch/low"; mkdir -p "$LOWD"; rm -f "$LOWD"/*.jsonl
        $PY - "$EV/api_batch/answers" "$LOWD" <<'PYEOF'
import glob, json, os, sys
# low-effort answers only; a refusal, a cut-off answer or a multiple-choice reply with no letter is left out as missing
for p in glob.glob(os.path.join(sys.argv[1], "*@low.jsonl")):
    rows = [json.loads(l) for l in open(p, encoding="utf-8")]
    keep = [r for r in rows if r.get("status", "completed") == "completed" and (r["cond"].startswith("open_") or r.get("pick"))]
    with open(os.path.join(sys.argv[2], os.path.basename(p)), "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in keep)
    print(f"{os.path.basename(p)}: {len(keep):,} of {len(rows):,} answers kept")
PYEOF
        J=""; ls "$EV"/api_batch/judged/*.jsonl >/dev/null 2>&1 && J="--judged $EV/api_batch/judged"
        $PY "$ROOT/scripts/pilot_eval.py" report $ITEMS --answers "$LOWD" $J --out "$EV/api_batch/report_full_low.txt" > /dev/null \
            && log "report: $EV/api_batch/report_full_low.txt" ;;
    *) sed -n '2,23p' "$0" ;;
esac
