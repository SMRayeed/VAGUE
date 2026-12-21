#!/bin/bash
# Experiments for the extended version of VAGUE-Page (December 2026). Everything reuses work/ as run_all.sh and extras.sh
# left it; nothing that exists is rerun or overwritten. New files: work/picks_*.csv, work/families_sapbert.jsonl,
# work/freetext_full_*.csv, results/ext/.
#
#   bash page_ext.sh report    login node, about two minutes, no model: every table that can be made from what is on
#                               disk (granularity of answers, coverage by depth, prior plus model, hand-off failures)
#   bash page_ext.sh setup     login node, needs network: the GPU environment if it is missing, SapBERT, the large model
#   bash page_ext.sh submit    one short one-GPU job each: the SapBERT linker, the family choice per model, and the
#                               open-ended questions at full size per model
#   bash page_ext.sh status    which jobs have finished, and the queue
#   bash page_ext.sh counts    login node, needs network: PubMed record counts for list members not cached yet
#
# Settings (environment): EXT_PICK_MODELS (Qwen2.5-7B and Qwen2.5-32B), EXT_FREE_MODELS (the three pooled models),
# EXT_FREETEXT_N (150 per page type), EXT_ENCODER (SapBERT), EXT_TAU (0.90), EXT_TIME (00:30:00), EXT_MEM (96G),
# EXT_PARTITION ($GPU_PARTITION), EXT_PY (a Python with CUDA torch and transformers; replaces $GPU_ENV_DIR),
# EXT_LOCAL=1 (run the jobs in this shell instead of sbatch).

set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$ROOT/config.sh"
# shellcheck disable=SC1091
[[ -f "$ROOT/config_extend.sh" ]] && source "$ROOT/config_extend.sh"
# shellcheck disable=SC1091
source "$ROOT/lib/common.sh"

CMD="${1:-}"
[[ -z "$CMD" || "$CMD" == "-h" || "$CMD" == "--help" ]] && { sed -n '2,17p' "$0"; exit 0; }
WORK="$ROOT/work"; RES="$ROOT/results"; EXT="$RES/ext"; LOGS="$ROOT/logs"; SCR="$ROOT/scripts"
mkdir -p "$WORK/done" "$EXT" "$LOGS"
export WORK RES LOGS

BIG_MODEL="${EXT_BIG_MODEL:-Qwen/Qwen2.5-32B-Instruct}"
PICK_MODELS="${EXT_PICK_MODELS-$RECOVER_MODEL $BIG_MODEL}"
FREE_MODELS="${EXT_FREE_MODELS-$POOL_MODELS}"
FREE_N="${EXT_FREETEXT_N:-150}"
ENCODER="${EXT_ENCODER:-cambridgeltl/SapBERT-from-PubMedBERT-fulltext}"
TAU="${EXT_TAU:-0.90}"
TIME="${EXT_TIME:-00:30:00}"; MEM="${EXT_MEM:-96G}"; PART="${EXT_PARTITION:-${GPU_PARTITION:-gpu}}"
GPU_ENV_DIR="${GPU_ENV_DIR:-$HOME/gpu_probe_env}"
LINKS="families_sapbert.jsonl"

use_py () {            # use_py gpu|cpu
    if [[ -n "${EXT_PY:-}" ]]; then PY="$EXT_PY"; export HF_HOME; return 0; fi
    if [[ "$1" == "gpu" ]]; then ENV_DIR="$GPU_ENV_DIR"; TORCH_INDEX="${GPU_TORCH_INDEX:-https://download.pytorch.org/whl/cu121}"; fi
    setup_env
}
have "$WORK/me_bal_union.csv" || die "run_all.sh has not finished: $WORK/me_bal_union.csv is missing"

jobs_list () {         # task model
    echo "link $ENCODER"
    local m
    for m in $PICK_MODELS; do echo "pick $m"; done
    for m in $FREE_MODELS; do echo "free $m"; done
}
marker () { echo "$WORK/done/ext_${1}_$(tag_of "$2").ok"; }

run_task () {          # run_task link|pick|free MODEL
    local task="$1" model="$2" tag th="${SLURM_CPUS_PER_TASK:-4}" g=() gd=()
    tag="$(tag_of "$model")"
    [[ -f "$(marker "$task" "$model")" ]] && { log "have $task $tag"; return 0; }
    if [[ "${USE_GPU:-0}" == "1" ]]; then g=(--gpu); gd=(--gpu --dtype bfloat16); fi
    export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
    case "$task" in
        link)
            ( cd "$WORK" && "$PY" "$SCR/family_link.py" link --encoder "$model" "${g[@]}" --links-out "$LINKS" ${EXT_LINK_ARGS:-} ) \
                > "$EXT/link_${tag}.txt" 2>&1 || return 1 ;;
        pick)
            local fam key style out
            for fam in string string_all sapbert; do
                key="$fam"; [[ "$fam" == "string_all" ]] && key="stringall"
                [[ "$fam" == "sapbert" ]] && { [[ -s "$WORK/$LINKS" ]] || { log "no $LINKS yet, SapBERT picks skipped"; continue; }; fam="$LINKS"; }
                for style in capped all; do
                    out="picks_${key}_${style}_${tag}.csv"
                    # the paper's own run (string, first ten, Qwen2.5-7B) is kept as it is
                    [[ "$key" == "string" && "$style" == "capped" && -s "$WORK/family_picks_${tag}.csv" ]] && continue
                    ( cd "$WORK" && "$PY" "$SCR/family_link.py" pick --pick-model "$model" --families "$fam" --tau "$TAU" \
                        --style "$style" --picks-out "$out" --threads "$th" --batch-size 8 "${gd[@]}" ) \
                        >> "$EXT/pick_${tag}.txt" 2>&1 || return 1
                done
            done
            [[ -s "$WORK/$LINKS" ]] || return 2 ;;
        free)
            local out="freetext_full_${tag}.csv"
            # answers the first run already collected are reused, not asked again
            [[ -f "$WORK/freetext_${tag}.csv.cache.jsonl" && ! -f "$WORK/$out.cache.jsonl" ]] \
                && cp "$WORK/freetext_${tag}.csv.cache.jsonl" "$WORK/$out.cache.jsonl"
            ( cd "$WORK" && "$PY" "$SCR/abstain_probe.py" --scored me_bal_union.csv \
                --wiki-cache wiki_cache --extra-text pubmed_cache \
                --ancestors mondo_child_parent.csv --names-cache gbif_cache \
                --per-band "$PER_BAND" --options 5 --distractors sibling \
                --model "$model" --threads "$th" --batch-size 8 --seed "$SEED" "${gd[@]}" \
                --freetext "$FREE_N" --out "$out" ) > "$EXT/freetext_full_${tag}.txt" 2>&1 || return 1 ;;
        *) die "unknown task $task" ;;
    esac
    touch "$(marker "$task" "$model")"
    log "done $task $tag"
}

report () {
    use_py cpu
    local E=(pkg_ind_d2d.csv pkg_con_d2dis.csv pkg_off_d2dis.csv) ft="freetext_*.csv" which="the first run (40 questions per page type)"
    if ls "$WORK"/freetext_full_*.csv >/dev/null 2>&1; then ft="freetext_full_*.csv"; which="the full-size run"; fi
    cd "$WORK" || die "no $WORK"
    log "1 of 4  granularity of open-ended answers, from $which"
    local G=(--check "$EXT/granularity_check.csv")
    local obo="${EXT_OBO:-${DATA:-$ROOT/data}/mondo.obo}" O=()
    if [[ -s "$obo" ]]; then O=(--obo "$obo"); else log "no $obo: answers are matched to the names in mondo_child_parent.csv only"; fi
    "$PY" "$SCR/granularity.py" --freetext "$WORK/$ft" --ancestors mondo_child_parent.csv --edges "${E[@]}" "${O[@]}" \
        "${G[@]}" --out "$EXT/granularity.txt" --csv "$EXT/granularity_answers.csv" > /dev/null || die "granularity.py failed"
    log "2 of 4  coverage of the family list by depth"
    "$PY" "$SCR/coverage_depth.py" --out "$EXT/coverage_depth.txt" --csv "$EXT/coverage_depth.csv" > /dev/null || die "coverage_depth.py failed"
    log "3 of 4  prior plus model inside the list"
    "$PY" "$SCR/prior_combo.py" --recover-cache "recover_$(tag_of "$RECOVER_MODEL")_clean.csv.cache.jsonl" \
        --out "$EXT/prior_combo.txt" > /dev/null || die "prior_combo.py failed"
    log "4 of 4  where the hand-off fails"
    local L=(); [[ -s "$WORK/$LINKS" ]] && L=(--links "$LINKS" --tau "$TAU")
    "$PY" "$SCR/handoff.py" --picks "family_picks_*.csv" "picks_*.csv" "${L[@]}" \
        --out "$EXT/handoff.txt" --csv "$EXT/handoff.csv" > /dev/null || die "handoff.py failed"
    echo; echo "reports in $EXT:"; ls -1 "$EXT"/*.txt | sed 's/^/  /'
    echo; echo "to read them:  cat $EXT/granularity.txt $EXT/coverage_depth.txt $EXT/prior_combo.txt $EXT/handoff.txt"
}

case "$CMD" in
    _task)
        use_py "$([[ "${USE_GPU:-0}" == "1" ]] && echo gpu || echo cpu)"
        run_task "$2" "$3"; rc=$?
        [[ $rc -eq 2 ]] && { log "pick $(tag_of "$3"): string picks done, SapBERT picks wait for the linker; submit again"; exit 0; }
        exit $rc ;;
    report) report ;;
    setup)
        has_network || die "setup downloads models: run it on a login node"
        if [[ -z "${EXT_PY:-}" ]]; then use_py gpu; else PY="$EXT_PY"; fi
        "$PY" -c 'import torch, transformers; print("torch", torch.__version__, "transformers", transformers.__version__)' \
            || die "this Python has no torch and transformers: set EXT_PY or GPU_ENV_DIR"
        # shellcheck disable=SC2086
        fetch_models $(printf '%s\n' $ENCODER $PICK_MODELS $FREE_MODELS | awk 'NF && !seen[$0]++')
        log "models are in $HF_HOME. next: bash page_ext.sh submit" ;;
    submit)
        link_id=""; n=0
        while read -r task model; do
            tag="$(tag_of "$model")"
            [[ -f "$(marker "$task" "$model")" ]] && { echo "done already: $task $tag"; continue; }
            if [[ "${EXT_LOCAL:-0}" == "1" ]]; then
                use_py "$([[ "${USE_GPU:-0}" == "1" ]] && echo gpu || echo cpu)"
                run_task "$task" "$model"; rc=$?
                [[ $rc -eq 0 || $rc -eq 2 ]] || die "$task $tag failed; see $EXT"
                continue
            fi
            command -v sbatch >/dev/null 2>&1 || die "sbatch not found"
            dep=(); [[ "$task" == "pick" && -n "$link_id" ]] && dep=(--dependency="afterany:$link_id")
            envs="USE_GPU=1"; [[ -n "${EXT_PY:-}" ]] && envs="$envs EXT_PY=$EXT_PY"
            jid=$(sbatch --parsable --account="$ACCOUNT" --partition="$PART" --gpus-per-node=1 --cpus-per-task=4 --mem="$MEM" \
                --time="$TIME" --job-name="cx_${task}_${tag}" --output="$LOGS/%x_%j.out" --chdir="$ROOT" "${dep[@]}" \
                --wrap="$envs bash $ROOT/page_ext.sh _task $task $model") || die "sbatch failed for $task $tag"
            [[ "$task" == "link" ]] && link_id="$jid"
            echo "submitted cx_${task}_${tag}: job $jid (1 GPU, $TIME, partition $PART)"; n=$((n + 1))
        done < <(jobs_list)
        echo "$n job(s) submitted. A job that runs out of time keeps what it scored: submit again and it continues."
        echo "when they finish: bash page_ext.sh counts; bash page_ext.sh report" ;;
    status)
        while read -r task model; do
            if [[ -f "$(marker "$task" "$model")" ]]; then echo "done     $task $(tag_of "$model")"; else echo "pending  $task $(tag_of "$model")"; fi
        done < <(jobs_list)
        echo "files: $(ls "$WORK"/picks_*.csv 2>/dev/null | wc -l) pick files, $(ls "$WORK"/freetext_full_*.csv 2>/dev/null | wc -l) full-size open-ended files, linker file $([[ -s "$WORK/$LINKS" ]] && echo yes || echo no)"
        command -v squeue >/dev/null 2>&1 && squeue -u "$USER" -o '%.10i %.40j %.3t %.11M %.11l %R' | grep -E 'JOBID|cx_' ;;
    counts)
        has_network || die "counts asks PubMed: run it on a login node"
        use_py cpu
        # the NCBI key is read from the environment or from ~/.vague_keys, never from the repository
        # shellcheck disable=SC1090
        [[ -z "${NCBI_API_KEY:-}" && -f "$HOME/.vague_keys" ]] && source "$HOME/.vague_keys"
        export NCBI_API_KEY="${NCBI_API_KEY:-}"
        L=(); [[ -s "$WORK/$LINKS" ]] && L=(--links "$LINKS" --tau "$TAU")
        ( cd "$WORK" && "$PY" "$SCR/handoff.py" --picks "family_picks_*.csv" "picks_*.csv" "${L[@]}" --fetch-counts \
            --contact "$CONTACT" --out "$EXT/handoff.txt" --csv "$EXT/handoff.csv" > /dev/null ) || die "fetching counts failed"
        log "counts are in $WORK/pubmed_pairs.jsonl. next: bash page_ext.sh report" ;;
    *) die "unknown command $CMD (see bash page_ext.sh --help)" ;;
esac
