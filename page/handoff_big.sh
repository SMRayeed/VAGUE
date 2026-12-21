#!/bin/bash
# The ontology hand-off with one large model (VAGUE-Page, Appendix K): the "choose the category" and "choose a
# member" steps rerun on the same 410 PrimeKG facts. Nothing that exists is rerun or overwritten.
#
#   bash handoff_big.sh check     login node, about a minute, no model: files, cache, patch, a dry run of both steps
#   bash handoff_big.sh submit    one job, 2 GPUs: category choice (page; page and abstracts; first ten), then the
#                                 member choice (recover.py)
#   bash handoff_big.sh status    which steps have finished, and the queue
#   bash handoff_big.sh report    login node, needs network: PubMed counts for new lists, then the hand-off table
#                                 and the member-choice comparison, in results/ext/
#
# New files: work/picks_string_capped_<tag>.csv, work/picks_stringall_capped_<tag>.csv,
# work/recover_<tag>_clean.csv (+ .cache.jsonl), results/ext/handoff_big_<tag>.txt, results/ext/prior_combo_<tag>.txt
#
# Settings (environment): HO_MODEL (Qwen/Qwen2.5-72B-Instruct, the larger member of the family already in the
# table; meta-llama/Llama-3.3-70B-Instruct also works), HO_HF_HOME (${VAGUE_SCRATCH}/hf), HO_PY (the
# Python in your shell), HO_GPUS (2), HO_MEM (200G), HO_TIME (08:00:00), HO_PARTITION ($GPU_PARTITION or gpu).

set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
[[ -f "$ROOT/config.sh" ]] && source "$ROOT/config.sh"
CMD="${1:-}"
[[ -z "$CMD" || "$CMD" == "-h" || "$CMD" == "--help" ]] && { sed -n '2,19p' "$0"; exit 0; }

WORK="$ROOT/work"; EXT="$ROOT/results/ext"; LOGS="$ROOT/logs"; SCR="$ROOT/scripts"
mkdir -p "$WORK/done" "$EXT" "$LOGS"
MODEL="${HO_MODEL:-Qwen/Qwen2.5-72B-Instruct}"
TAG="${MODEL##*/}"
HFH="${HO_HF_HOME:-${VAGUE_SCRATCH}/hf}"
NGPU="${HO_GPUS:-2}"; MEM="${HO_MEM:-200G}"; TIME="${HO_TIME:-08:00:00}"
PART="${HO_PARTITION:-${GPU_PARTITION:-gpu}}"
ACCT="${ACCOUNT:-${ACCOUNT}}"; [[ "$ACCT" == "PAS0000" ]] && ACCT=${ACCOUNT}
PY="${HO_PY:-$(command -v python3 || command -v python)}"
STEPS="pick_string pick_stringall recover"

die () { echo "error: $*" >&2; exit 1; }
log () { echo "[$(date '+%F %T')] $*"; }
mark () { echo "$WORK/done/ho_${1}_${TAG}.ok"; }

out_of () {            # step -> output file
    case "$1" in
        pick_string)    echo "picks_string_capped_${TAG}.csv" ;;
        pick_stringall) echo "picks_stringall_capped_${TAG}.csv" ;;
        recover)        echo "recover_${TAG}_clean.csv" ;;
    esac
}

run_step () {          # run_step STEP [extra args for a dry run]
    local s="$1"; shift
    local out; out="$(out_of "$s")"
    case "$s" in
        pick_string|pick_stringall)
            local fam=string; [[ "$s" == "pick_stringall" ]] && fam=string_all
            ( cd "$WORK" && "$PY" "$SCR/family_link.py" pick --pick-model "$MODEL" --families "$fam" --tau 0.90 \
                --style capped --picks-out "$out" --threads 8 --batch-size 8 --gpu --dtype bfloat16 "$@" ) ;;
        recover)
            ( cd "$WORK" && "$PY" "$SCR/recover.py" --scored me_bal_union.csv \
                --wiki-cache wiki_cache --extra-text pubmed_cache \
                --ancestors mondo_child_parent.csv --names-cache gbif_cache \
                --expand-depth "${EXPAND_DEPTH:-2}" --max-candidates "${MAX_CANDIDATES:-64}" \
                --model "$MODEL" --threads 8 --batch-size 8 --gpu --seed "${SEED:-0}" --out "$out" "$@" ) ;;
    esac
}

case "$CMD" in
    check)
        ok=1
        echo "model $MODEL, Python $PY"
        "$PY" -c 'import torch, transformers; print("torch", torch.__version__, "transformers", transformers.__version__)' \
            || { echo "  this Python has no torch and transformers: activate myenv_py312 or set HO_PY"; ok=0; }
        for f in me_bal_union.csv mondo_child_parent.csv family_picks_Qwen2.5-7B-Instruct.csv; do
            [[ -s "$WORK/$f" ]] && echo "  have work/$f" || { echo "  MISSING work/$f"; ok=0; }
        done
        for d in wiki_cache pubmed_cache; do [[ -d "$WORK/$d" ]] && echo "  have work/$d" || { echo "  MISSING work/$d"; ok=0; }; done
        repo="$HFH/hub/models--${MODEL//\//--}"
        if [[ -d "$repo/snapshots" ]] && ls "$repo"/snapshots/*/*.safetensors >/dev/null 2>&1; then
            echo "  model cached: $repo ($(du -sh "$repo" 2>/dev/null | cut -f1))"
        else echo "  MODEL NOT FOUND under $HFH/hub (set HO_HF_HOME)"; ok=0; fi
        "$PY" "$SCR/patch_big.py" "$SCR" || ok=0
        echo "dry run, choose the category (stand-in model, no GPU):"
        ( cd "$WORK" && "$PY" "$SCR/family_link.py" pick --pick-model test --families string --tau 0.90 --style capped \
            --picks-out "/tmp/ho_check_$$.csv" 2>&1 | tail -n 2 ) || { echo "  category step failed"; ok=0; }
        rm -f "/tmp/ho_check_$$.csv" "/tmp/ho_check_$$.csv.cache.jsonl"
        echo "dry run, choose a member (no model):"
        run_step recover --dry-run 2>&1 | tail -n 6 || { echo "  member step failed"; ok=0; }
        [[ $ok -eq 1 ]] && echo "check passed: bash handoff_big.sh submit" || { echo "check FAILED: paste the lines above"; exit 1; } ;;
    _job)
        export HF_HOME="$HFH" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PAGE_DTYPE=bfloat16 PAGE_SELFCHECK_TOL=0.05
        nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/gpu: /'
        for s in $STEPS; do
            [[ -f "$(mark "$s")" ]] && { log "have $s"; continue; }
            log "start $s"
            run_step "$s" > "$EXT/ho_${s}_${TAG}.txt" 2>&1 || { log "FAILED $s: see results/ext/ho_${s}_${TAG}.txt"; exit 1; }
            touch "$(mark "$s")"; log "done $s"
        done ;;
    submit)
        command -v sbatch >/dev/null 2>&1 || die "sbatch not found"
        "$PY" "$SCR/patch_big.py" "$SCR" >/dev/null || die "patch failed: run bash handoff_big.sh check"
        left=0; for s in $STEPS; do [[ -f "$(mark "$s")" ]] || left=1; done
        [[ $left -eq 0 ]] && { echo "all steps done for $TAG: bash handoff_big.sh report"; exit 0; }
        jid=$(sbatch --parsable --account="$ACCT" --partition="$PART" --gpus-per-node="$NGPU" --cpus-per-task=8 \
            --mem="$MEM" --time="$TIME" --job-name="ho_${TAG}" --output="$LOGS/%x_%j.out" --chdir="$ROOT" \
            --wrap="HO_MODEL=$MODEL HO_HF_HOME=$HFH HO_PY=$PY bash $ROOT/handoff_big.sh _job") || die "sbatch failed"
        echo "submitted ho_${TAG}: job $jid ($NGPU GPUs, $TIME, partition $PART)"
        echo "a job that runs out of time keeps what it scored: submit again and it continues" ;;
    status)
        for s in $STEPS; do
            if [[ -f "$(mark "$s")" ]]; then echo "  done     $s"
            else
                n=0; c="$WORK/$(out_of "$s").cache.jsonl"; [[ -f "$c" ]] && n=$(wc -l < "$c")
                echo "  pending  $s   ($n scores cached)"
            fi
        done
        command -v squeue >/dev/null 2>&1 && { squeue -u "$USER" -o '%.10i %.30j %.3t %.11M %.11l %R' | grep -E 'JOBID|ho_' || true; } ;;
    report)
        for s in $STEPS; do [[ -f "$(mark "$s")" ]] || die "$s has not finished (bash handoff_big.sh status)"; done
        log "PubMed counts for list members not cached yet (login node, network)"
        bash "$ROOT/page_ext.sh" counts || die "counts failed"
        log "hand-off table, every method on disk (the new rows are the $TAG ones)"
        bash "$ROOT/page_ext.sh" report > /dev/null || die "page_ext.sh report failed"
        { echo "Hand-off rows for $TAG, then the full table"; echo
          grep -E "$TAG" "$EXT/handoff.txt" || true; echo; cat "$EXT/handoff.txt"; } > "$EXT/handoff_big_${TAG}.txt"
        log "choosing a member: prior, $TAG, and the two together"
        ( cd "$WORK" && "$PY" "$SCR/prior_combo.py" --recover-cache "recover_${TAG}_clean.csv.cache.jsonl" \
            --out "$EXT/prior_combo_${TAG}.txt" > /dev/null ) || die "prior_combo.py failed"
        echo; echo "to read them:  cat $EXT/prior_combo_${TAG}.txt $EXT/handoff_big_${TAG}.txt" ;;
    *) die "unknown command $CMD (see bash handoff_big.sh --help)" ;;
esac
