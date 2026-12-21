#!/bin/bash
# VAGUE-Large: a larger, automatically labeled set for training and for estimates at scale. Same labels,
# checks and distractors as Eval; looser caps; no bridge or chain of Eval reused. Written under $ARA_ROOT
# (${VAGUE_SCRATCH}/ara_ext); the main project's folders are only read.
#
#   bash run_large.sh census    a deeper census: PrimeKG and GloBI read more edges per bridge, Wikidata samples more
#                               bridges per chain type (three CPU jobs). Gene pathways reuses its full census.
#   bash run_large.sh build     items for the four domains (one CPU job), then the balance rules and the splits
#   bash run_large.sh local     three models, no passage and both passages only (one GPU job each)
#   bash run_large.sh report    the report on Large, in large/report_full.txt
#   bash run_large.sh audit     a spot audit of Large: 50 questions, the same two sheets as the Eval audit (no judge sheet)
#   bash run_large.sh status    census, items per cell, answers, jobs
#
# Order: census, build, local, report. Run each step again to resume it.

set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$ROOT/config.sh"
[[ -n "$PY_MODULE" ]] && command -v module >/dev/null 2>&1 && module load "$PY_MODULE"
export ARA_ROOT
SCR="$ROOT/scripts"; LOGS="$ARA_ROOT/logs"; RESL="$ARA_ROOT/results_large"; LARGE="$ARA_ROOT/large"
WIKI="$ARA_ROOT/cache/wiki"; NAMES="$ARA_ROOT/cache/names"; SPARQL="$ARA_ROOT/cache/sparql"
EVAL_ITEMS="$ARA_ROOT/eval4/items_*.jsonl"
log () { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }
die () { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }
[[ "$ARA_ROOT" == "$MAIN_ROOT" ]] && die "ARA_ROOT is the main project's folder; Large must be written elsewhere"
mkdir -p "$RESL" "$LARGE/built" "$LOGS"
need_sbatch () { command -v sbatch >/dev/null 2>&1 || die "sbatch not found"; }
ngpu () { local n=1; [[ "$1" =~ (24B|27b|32B|30B) ]] && n=${EXT_BIG_GPUS:-2}; echo "$n"; }

# work folder and census folder of each domain
work_of () { case "$1" in primekg|globi) echo "$MAIN_ROOT/work/$1" ;; wikidata) echo "$ARA_ROOT/work_large/wikidata" ;; genepath) echo "$ARA_ROOT/work/genepath" ;; esac; }
res_of ()  { case "$1" in genepath) echo "$ARA_ROOT/results_full/genepath" ;; *) echo "$RESL/$1" ;; esac; }

case "${1:-}" in
    census)
        need_sbatch
        ls $EVAL_ITEMS >/dev/null 2>&1 || die "no Eval items in $ARA_ROOT/eval4; run: bash run_gene.sh report first"
        for g in primekg globi wikidata; do
            [[ -s "$(res_of $g)/census_chains.csv" && "${FORCE:-0}" != 1 ]] && { log "$g: Large census already done (FORCE=1 to redo)"; continue; }
            case "$g" in primekg) set_="$LARGE_PRIMEKG"; pairs="" ;; globi) set_="$LARGE_GLOBI"; pairs="--pairs 'feedsOn>feedsOn'" ;;
                         wikidata) set_="$LARGE_WIKIDATA"; pairs="" ;; esac
            read -r b i o <<< "$set_"
            w=$(work_of $g); r=$(res_of $g)
            prep=""
            if [[ "$g" == wikidata ]]; then
                prep="[ -s $w/edges.csv ] || $PY $SCR/prep_wikidata.py --out $w --cache $SPARQL --bridges $b --in-cap $i --out-cap $o \
--pool $LARGE_WD_POOL --contact '$CONTACT' --seed $SEED; "
            else
                [[ -s "$w/edges.csv" ]] || { log "$w is missing; skipped $g"; continue; }
            fi
            cmd="set -e; $prep\
$PY $SCR/chain_census.py --graph $g --work $w --out $r --stage graph --seed $SEED $pairs; \
$PY $SCR/chain_census.py --graph $g --work $w --out $r --stage text --seed $SEED $pairs --wiki-cache $WIKI --names-cache $NAMES \
--bridges $b --in-per-bridge $i --out-per-bridge $o --target $TARGET --contact '$CONTACT'; echo CENSUS DONE"
            id=$(sbatch --parsable --account="$ACCOUNT" --partition="$PARTITION" --cpus-per-task=2 --mem=64G --time="$FULL_TIME_CENSUS" \
                --job-name="large_census_$g" --output="$LOGS/large_census_${g}_%j.out" --chdir="$ROOT" --wrap="$cmd") || die "sbatch failed for $g"
            log "submitted the Large census for $g ($b bridges, $i edges in and $o out per bridge): job $id"
        done
        log "gene pathways reuses $(res_of genepath). Logs end with CENSUS DONE; then: bash run_large.sh status, bash run_large.sh build" ;;
    build)
        need_sbatch
        for g in primekg globi wikidata genepath; do
            [[ -s "$(res_of $g)/census_chains.csv" ]] || die "no census for $g in $(res_of $g); run: bash run_large.sh census, and wait"
        done
        if [[ -s "$LARGE/final/large_summary.txt" ]]; then
            k=1; while [[ -e "$LARGE/build_$k" ]]; do k=$((k + 1)); done
            mkdir -p "$LARGE/build_$k" && mv "$LARGE/built" "$LARGE/final" "$LARGE/build_$k/" && mkdir -p "$LARGE/built"
            log "the earlier Large build was moved to $LARGE/build_$k"
        fi
        cmd="set -e"
        for g in primekg globi wikidata genepath; do
            w=$(work_of $g); r=$(res_of $g); role=""
            [[ "$g" == wikidata || "$g" == genepath ]] && role="--role-distractors"
            cmd="$cmd; echo '== $g'; \
$PY $SCR/build_items.py --graph $g --work $w --census $r --wiki-cache $WIKI --names-cache $NAMES $role \
--per-key $LARGE_PER_KEY --per-silent $LARGE_PER_SILENT --per-bridge $LARGE_PER_BRIDGE --seed $SEED --id-prefix L- \
--exclude '$EVAL_ITEMS' --exclude-mode $LARGE_EXCLUDE --out $LARGE/built/items_$g.jsonl; \
$PY $SCR/build_hop1_items.py --graph $g --work $w --census $r --wiki-cache $WIKI --names-cache $NAMES --contact '$CONTACT' \
--per-state $LARGE_HOP1_PER_STATE --tries $((LARGE_HOP1_PER_STATE * 15)) --seed $SEED --id-prefix L- \
--exclude '$EVAL_ITEMS' --exclude-mode $LARGE_EXCLUDE --out $LARGE/built/items_hop1_$g.jsonl"
        done
        cmd="$cmd; $PY $SCR/trim_large.py --items '$LARGE/built/items_*.jsonl' --out $LARGE/final; echo BUILD DONE"
        id=$(sbatch --parsable --account="$ACCOUNT" --partition="$PARTITION" --cpus-per-task=2 --mem=48G --time="$FULL_TIME_BUILD" \
            --job-name=large_build --output="$LOGS/large_build_%j.out" --chdir="$ROOT" --wrap="$cmd") || die "sbatch failed"
        log "submitted large_build: job $id. Log ends with BUILD DONE and the table of kept items; then: bash run_large.sh local" ;;
    local)
        need_sbatch
        ls "$LARGE"/final/items_*.jsonl >/dev/null 2>&1 || die "no Large items yet; run: bash run_large.sh build"
        for m in $LARGE_MODELS; do
            ng=$(ngpu "$m")
            id=$(sbatch --parsable --account="$ACCOUNT" --partition="$GPU_PARTITION" --gpus-per-node=$ng --cpus-per-task=4 \
                --mem=96G --time="$FULL_TIME_MODEL" --job-name="large_${m##*/}" --output="$LOGS/large_model_%x_%j.out" --chdir="$ROOT" \
                --wrap="$PY $SCR/pilot_local.py --items '$LARGE/final/items_*.jsonl' --model $m --out $LARGE/answers --conds $LARGE_CONDS") \
                || die "sbatch failed for $m"
            log "submitted $m: job $id"
        done
        log "when they finish: bash run_large.sh report" ;;
    report)
        ls "$LARGE"/answers/*.jsonl >/dev/null 2>&1 || die "no answers yet"
        "$PY" "$SCR/pilot_eval.py" report --items "$LARGE/final/items_*.jsonl" --answers "$LARGE/answers" \
            --out "$LARGE/report_full.txt" > /dev/null || die "report failed"
        log "report: $LARGE/report_full.txt (items per cell and split: $LARGE/final/large_summary.txt)"
        log "headline: sed -n '/=== 1. Family-only against silent/,/=== 3. Robustness/p' $LARGE/report_full.txt" ;;
    audit)
        ls "$LARGE"/final/items_*.jsonl >/dev/null 2>&1 || die "no Large items yet"
        "$PY" "$SCR/make_audit.py" make --items "$LARGE/final/items_*.jsonl" --out "$LARGE/audit" --n-items "${AUDIT_N:-50}" \
            --n-judge 0 --id-prefix G --seed "$SEED" ;;
    status)
        for g in primekg globi wikidata genepath; do
            f="$(res_of $g)/census.txt"
            echo "--- census $g ($(res_of $g))"
            if [[ -s "$f" ]]; then sed -n '/=== Summary/,/^network/p' "$f" | grep -v "^$" | sed 's/^/  /' | head -40
                grep -A5 "measured chains with both pages" "$f" | sed 's/^/  /'
            else echo "  not finished"; fi
        done
        echo "--- Large items"
        [[ -s "$LARGE/final/large_summary.txt" ]] && sed 's/^/  /' "$LARGE/final/large_summary.txt" || echo "  not built"
        echo "--- answers"
        for p in "$LARGE"/answers/*.jsonl; do [[ -e "$p" ]] && printf '  %-40s %8s answers\n' "$(basename "$p" .jsonl)" "$(wc -l < "$p")"; done
        command -v squeue >/dev/null 2>&1 && { echo "--- jobs"; squeue -u "$USER" -o "%.10i %.28j %.3t %.11M %.11l"; } ;;
    *) sed -n '2,13p' "$0" ;;
esac
