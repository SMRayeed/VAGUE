#!/bin/bash
# VAGUE-Page on the models of the two-hop benchmark (December 2026). Runs every VAGUE-Page measurement (multiple
# choice on unedited pages, the counterfactual edit, open-ended answers for granularity, in PrimeKG and GloBI) for
# the nine main LLMs and the three 70B to 78B LLMs, so that VAGUE-Page uses the same models as the rest of the paper.
# Nothing that exists is rerun or overwritten: a model's output file that is already on disk is kept (Qwen2.5-7B's
# from the first run are reused).
#
#   bash page_vp.sh check     login node, no GPU: the Python, the transformers version, which model weights are in the
#                              cache, that both question sets build (dry run), and which outputs exist
#   bash page_vp.sh test      one short GPU job: a few questions per task for four models that load in different ways
#   bash page_vp.sh submit    one GPU job per model, running all of its tasks; done tasks are skipped
#   bash page_vp.sh status    tasks done per model, and the queue
#   bash page_vp.sh report    login node: tables per group of models in results/vp/
#
# Settings (environment): VP_PY (a Python with CUDA torch and transformers 4.57 or newer; default: python3 on your
# PATH, which should be the environment that ran the two-hop models), VP_HF_HOME (where the weights are; default:
# your HF_HOME), VP_BIG_HF_HOME (for the 70B to 78B weights; default: VP_HF_HOME), VP_MODELS (default: the twelve),
# VP_TASKS, VP_FREE_N (150 open-ended questions per page type), VP_BATCH (4), VP_PARTITION ($GPU_PARTITION),
# VP_TIME_1 / VP_TIME_2 / VP_TIME_4 (time limit for 1, 2 and 4 GPU jobs), VP_OBO (mondo.obo for the report).

set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USER_HF_HOME="${HF_HOME:-}"          # before config.sh sets its own default
# shellcheck disable=SC1091
source "$ROOT/config.sh"
# shellcheck disable=SC1091
[[ -f "$ROOT/config_extend.sh" ]] && source "$ROOT/config_extend.sh"
# shellcheck disable=SC1091
[[ -f "$ROOT/config_globi.sh" ]] && source "$ROOT/config_globi.sh"
# shellcheck disable=SC1091
source "$ROOT/lib/common.sh"

CMD="${1:-}"
[[ -z "$CMD" || "$CMD" == "-h" || "$CMD" == "--help" ]] && { sed -n '2,20p' "$0"; exit 0; }
WORK="$ROOT/work"; GWORK="$ROOT/globi/work"; RES="$ROOT/results"; VPR="$RES/vp"; LOGS="$ROOT/logs"; SCR="$ROOT/scripts"
mkdir -p "$VPR" "$LOGS"

MAIN="Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-14B-Instruct Qwen/Qwen3-VL-8B-Instruct Qwen/Qwen3-VL-32B-Instruct \
google/gemma-3-12b-it google/gemma-3-27b-it OpenGVLab/InternVL3_5-8B-HF mistralai/Mistral-Small-3.1-24B-Instruct-2503 \
meta-llama/Llama-3.2-11B-Vision-Instruct"
BIG="meta-llama/Llama-3.3-70B-Instruct Qwen/Qwen2.5-72B-Instruct OpenGVLab/InternVL3-78B-hf"
MODELS="${VP_MODELS:-$MAIN $BIG}"
TASKS="${VP_TASKS:-clean edit_family edit_remove free globi_clean globi_edit_family globi_edit_remove}"
FREE_N="${VP_FREE_N:-150}"; BATCH="${VP_BATCH:-4}"; PART="${VP_PARTITION:-${GPU_PARTITION:-gpu}}"
PY="${VP_PY:-python3}"; PY="$(command -v "$PY" 2>/dev/null || echo "$PY")"
HFH="${VP_HF_HOME:-${USER_HF_HOME:-$HOME/.cache/huggingface}}"
BHFH="${VP_BIG_HF_HOME:-$HFH}"
if [[ ! -s "$GWORK/globi_tiers.csv" ]]; then     # no GloBI run in this repository: its tasks are left out
    TASKS="$(printf '%s\n' $TASKS | grep -v '^globi_' | paste -sd' ' -)"
fi
OBO="${VP_OBO:-${EXT_OBO:-${VAGUE_SCRATCH}/ara/data/mondo.obo}}"

ngpu () { case "$1" in *70B*|*72B*|*78B*) echo 4 ;; *24B*|*27b*|*32B*) echo 2 ;; *) echo 1 ;; esac; }
hf_of () { case "$1" in *70B*|*72B*|*78B*) echo "$BHFH" ;; *) echo "$HFH" ;; esac; }
is_big () { case " $BIG " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }

out_of () {            # out_of TASK TAG -> dir and file name of the task's output
    case "$1" in
        clean)              echo "$WORK abstain_${2}_clean.csv" ;;
        edit_family)        echo "$WORK abstain_${2}_edit_family.csv" ;;
        edit_remove)        echo "$WORK abstain_${2}_edit_remove.csv" ;;
        free)               echo "$WORK freetext_full_${2}.csv" ;;
        globi_clean)        echo "$GWORK abstain_${2}_clean.csv" ;;
        globi_edit_family)  echo "$GWORK abstain_${2}_edit_family.csv" ;;
        globi_edit_remove)  echo "$GWORK abstain_${2}_edit_remove.csv" ;;
        *) die "unknown task $1" ;;
    esac
}
done_task () { local d f; read -r d f < <(out_of "$1" "$2"); [[ -s "$d/$f" ]]; }

pkg_args () {          # the PrimeKG question set, exactly as pipeline.sh builds it
    printf '%s\n' --scored me_bal_union.csv --wiki-cache wiki_cache --extra-text pubmed_cache \
        --ancestors mondo_child_parent.csv --names-cache gbif_cache \
        --per-band "$PER_BAND" --options 5 --distractors sibling --seed "$SEED"
}
globi_args () {        # the GloBI question set, exactly as globi.sh builds it
    printf '%s\n' --scored globi_tiers.csv --wiki-cache wiki_cache \
        --ancestors globi_child_parent.csv --ancestor-cols child,parent \
        --names redirects --names-cache gbif_cache --depth 2 \
        --per-band "$GLOBI_PER_BAND" --options 5 --distractors sibling \
        --partners globi_edges.csv --seed "$SEED"
}

run_one () {           # run_one TASK MODEL [extra args...]: one task in its work directory
    local task="$1" model="$2"; shift 2
    local tag d f A=() X=() env=()
    tag="$(tag_of "$model")"; read -r d f < <(out_of "$task" "$tag")
    case "$task" in
        globi_*) mapfile -t A < <(globi_args); env=(NT_ABBREV_BINOMIALS=1) ;;
        *)       mapfile -t A < <(pkg_args) ;;
    esac
    case "$task" in
        *edit_family) X=(--edit to_family --conditions passage) ;;
        *edit_remove) X=(--edit remove --conditions passage) ;;
        free)         X=(--freetext "$FREE_N") ;;
    esac
    [[ -d "$d" ]] || { log "no $d: $task skipped"; return 0; }
    ( cd "$d" && env "${env[@]}" "$PY" "$SCR/abstain_probe.py" "${A[@]}" "${X[@]}" --model "$model" \
        --threads "${SLURM_CPUS_PER_TASK:-8}" --batch-size "$BATCH" --gpu --dtype bfloat16 "$@" )
}

run_model () {         # all tasks of one model, in this shell (inside a job)
    local model="$1" tag t rc=0
    tag="$(tag_of "$model")"
    export HF_HOME="$(hf_of "$model")" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    for t in $TASKS; do
        if done_task "$t" "$tag"; then log "have $t $tag"; continue; fi
        local d f; read -r d f < <(out_of "$t" "$tag")
        log "run $t $tag"
        run_one "$t" "$model" --out "$f" > "$VPR/run_${t}_${tag}.txt" 2>&1 || { warn "$t $tag failed; see $VPR/run_${t}_${tag}.txt"; rc=1; continue; }
        log "done $t $tag"
    done
    return $rc
}

case "$CMD" in
    _model) run_model "$2" ;;
    _test)
        export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$HFH"
        mkdir -p "$WORK/vp_test" "$GWORK/vp_test" 2>/dev/null
        for m in Qwen/Qwen3-VL-8B-Instruct OpenGVLab/InternVL3_5-8B-HF meta-llama/Llama-3.2-11B-Vision-Instruct google/gemma-3-12b-it; do
            tag="$(tag_of "$m")"; t0=$(date +%s)
            run_one clean "$m" --limit 6 --out "vp_test/clean_${tag}.csv" > "$VPR/test_clean_${tag}.txt" 2>&1 \
                && echo "TEST $tag clean ok" || echo "TEST $tag clean FAILED: see $VPR/test_clean_${tag}.txt"
            run_one free "$m" --freetext 2 --limit 60 --out "vp_test/free_${tag}.csv" > "$VPR/test_free_${tag}.txt" 2>&1 \
                && echo "TEST $tag open-ended ok" || echo "TEST $tag open-ended FAILED: see $VPR/test_free_${tag}.txt"
            if [[ -d "$GWORK" ]]; then
                run_one globi_clean "$m" --limit 6 --out "vp_test/globi_clean_${tag}.csv" > "$VPR/test_globi_${tag}.txt" 2>&1 \
                    && echo "TEST $tag GloBI ok" || echo "TEST $tag GloBI FAILED: see $VPR/test_globi_${tag}.txt"
            fi
            echo "  $tag: $(( $(date +%s) - t0 )) s for the three tests"
            for f in "$WORK/vp_test/clean_${tag}.csv" "$WORK/vp_test/free_${tag}.csv"; do
                [[ -s "$f" ]] && { echo "  $(basename "$f"):"; head -4 "$f" | cut -c1-160 | sed 's/^/    /'; }
            done
        done
        echo "VP TEST DONE" ;;
    check)
        echo "Python: $PY"
        "$PY" - <<'PYEOF' || die "this Python cannot import torch and transformers: set VP_PY to the Python that ran the two-hop models"
import torch, transformers
v = tuple(int(x) for x in transformers.__version__.split(".")[:2])
print(f"torch {torch.__version__}, transformers {transformers.__version__}")
if v < (4, 57):
    print("STOP: Qwen3-VL needs transformers 4.57 or newer; set VP_PY to the Python of the two-hop runs")
    raise SystemExit(1)
PYEOF
        echo; echo "model weights (config.json in the cache):"
        for m in $MODELS; do
            h="$(hf_of "$m")"
            HF_HOME="$h" "$PY" -c "
import sys
from huggingface_hub import try_to_load_from_cache
p = try_to_load_from_cache('$m', 'config.json')
print(f'  {\"$m\":<48} ' + ('cached' if isinstance(p, str) else 'NOT IN $h'))" 2>/dev/null || echo "  $m: could not check"
        done
        echo; echo "question sets (dry run, no model):"
        have "$WORK/me_bal_union.csv" || die "no $WORK/me_bal_union.csv: run_all.sh has not finished"
        if out=$(cd "$WORK" && "$PY" "$SCR/abstain_probe.py" $(pkg_args) --dry-run 2>&1); then
            echo "  PrimeKG: $(grep -m1 'questions (' <<< "$out")"
        else echo "  PrimeKG dry run FAILED:"; tail -n 5 <<< "$out"; fi
        if [[ -s "$GWORK/globi_tiers.csv" ]]; then
            if out=$(cd "$GWORK" && NT_ABBREV_BINOMIALS=1 "$PY" "$SCR/abstain_probe.py" $(globi_args) --dry-run 2>&1); then
                echo "  GloBI: $(grep -m1 'questions (' <<< "$out")"
            else echo "  GloBI dry run FAILED:"; tail -n 5 <<< "$out"; fi
        else
            echo "  no $GWORK/globi_tiers.csv: the GloBI tasks will be skipped"
        fi
        echo; bash "$0" status | grep -v JOBID
        echo; echo "next: bash page_vp.sh test" ;;
    test)
        command -v sbatch >/dev/null 2>&1 || die "sbatch not found"
        jid=$(sbatch --parsable --account="$ACCOUNT" --partition="$PART" --gpus-per-node=1 --cpus-per-task=8 --mem=96G \
            --time=01:00:00 --job-name=vp_test --output="$LOGS/vp_test_%j.out" --chdir="$ROOT" \
            --wrap="VP_PY=$PY VP_HF_HOME=$HFH bash $ROOT/page_vp.sh _test") || die "sbatch failed"
        echo "submitted the test: job $jid. When it is done:  tail -n 30 $LOGS/vp_test_${jid}.out" ;;
    submit)
        command -v sbatch >/dev/null 2>&1 || die "sbatch not found"
        n=0
        for m in $MODELS; do
            tag="$(tag_of "$m")"; left=0
            for t in $TASKS; do done_task "$t" "$tag" || left=$((left + 1)); done
            [[ $left -eq 0 ]] && { echo "done already: $tag"; continue; }
            g=$(ngpu "$m")
            case $g in 4) tm="${VP_TIME_4:-16:00:00}"; mem=300G ;; 2) tm="${VP_TIME_2:-08:00:00}"; mem=180G ;; *) tm="${VP_TIME_1:-04:00:00}"; mem=96G ;; esac
            jid=$(sbatch --parsable --account="$ACCOUNT" --partition="$PART" --gpus-per-node="$g" --cpus-per-task=8 \
                --mem="$mem" --time="$tm" --job-name="vp_${tag}" --output="$LOGS/vp_%x_%j.out" --chdir="$ROOT" \
                --wrap="VP_PY=$PY VP_HF_HOME=$HFH VP_BIG_HF_HOME=$BHFH VP_TASKS='$TASKS' bash $ROOT/page_vp.sh _model $m") \
                || die "sbatch failed for $tag"
            echo "submitted vp_${tag}: job $jid ($g GPU, $tm, $left task(s) left)"; n=$((n + 1))
        done
        echo "$n job(s). A job that reaches its time limit keeps what it scored: submit again and it continues."
        echo "when they finish: bash page_vp.sh report" ;;
    status)
        for m in $MODELS; do
            tag="$(tag_of "$m")"; k=0; tot=0; miss=""
            for t in $TASKS; do tot=$((tot + 1)); if done_task "$t" "$tag"; then k=$((k + 1)); else miss="$miss $t"; fi; done
            printf '  %-40s %d of %d tasks%s\n' "$tag" "$k" "$tot" "${miss:+   left:$miss}"
        done
        if command -v squeue >/dev/null 2>&1; then squeue -u "$USER" -o '%.10i %.36j %.3t %.11M %.11l %R' | grep -E 'JOBID|vp_' || true; fi ;;
    report)
        cd "$WORK" || die "no $WORK"
        tags () { local m; for m in "$@"; do tag_of "$m"; done | paste -sd, -; }
        G_MAIN="$(tags $MAIN)"; G_BIG="$(tags $BIG)"; G_ORIG="$(tags $POOL_MODELS)"
        O=(); [[ -s "$OBO" ]] && O=(--obo "$OBO") || log "no $OBO: answers are matched to the names in mondo_child_parent.csv only"
        GR=()
        for g in main:$G_MAIN big:$G_BIG orig:$G_ORIG; do
            name="${g%%:*}"; IFS=, read -r -a T <<< "${g#*:}"
            ft=(); cl=(); ef=(); er=(); gc=(); gef=(); ger=()
            for t in "${T[@]}"; do
                [[ -s "freetext_full_$t.csv" ]] && ft+=("freetext_full_$t.csv")
                [[ -s "abstain_${t}_clean.csv" ]] && cl+=(--csv "abstain_${t}_clean.csv")
            done
            if [[ ${#ft[@]} -gt 0 ]]; then
                log "$name: granularity of open-ended answers, ${#ft[@]} model(s)"
                "$PY" "$SCR/granularity.py" --freetext "${ft[@]}" --ancestors mondo_child_parent.csv \
                    --edges pkg_ind_d2d.csv pkg_con_d2dis.csv pkg_off_d2dis.csv "${O[@]}" \
                    --out "$VPR/granularity_${name}.txt" --csv "$VPR/granularity_answers_${name}.csv" > /dev/null \
                    || warn "granularity.py failed for $name"
                GR+=(--gran "$name=$VPR/granularity_answers_${name}.csv")
            fi
            [[ ${#cl[@]} -gt 0 ]] && "$PY" "$SCR/abstain_report.py" "${cl[@]}" --pool > "$VPR/abstain_primekg_${name}.txt" 2>&1
            if [[ -d "$GWORK" ]]; then
                cl=(); for t in "${T[@]}"; do [[ -s "$GWORK/abstain_${t}_clean.csv" ]] && cl+=(--csv "$GWORK/abstain_${t}_clean.csv"); done
                [[ ${#cl[@]} -gt 0 ]] && "$PY" "$SCR/abstain_report.py" "${cl[@]}" --pool > "$VPR/abstain_globi_${name}.txt" 2>&1
            fi
        done
        "$PY" "$SCR/vp_summary.py" --group "main=$G_MAIN" --group "big=$G_BIG" --group "orig=$G_ORIG" \
            --primekg "$WORK" --globi "$GWORK" "${GR[@]}" --out "$VPR/summary.txt" > /dev/null || die "vp_summary.py failed"
        echo; echo "reports in $VPR:"; ls -1 "$VPR"/*.txt | grep -v '/run_\|/test_' | sed 's/^/  /'
        echo; echo "to read the summary:  cat $VPR/summary.txt" ;;
    *) die "unknown command $CMD (see bash page_vp.sh --help)" ;;
esac
