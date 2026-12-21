#!/bin/bash
# Gene pathways, full build for VAGUE-Eval. Same caps and conditions as the main full build, written
# under $ARA_ROOT (${VAGUE_SCRATCH}/ara_ext). The main project's folders are only read.
#
#   bash run_gene.sh census    a larger census of gene pathways, into results_full/genepath (one CPU job)
#   bash run_gene.sh build     items, first-hop items, lookup, baselines, robustness subset (one CPU job), then the
#                              dense and two-step retrievers (one GPU job that starts after it)
#   bash run_gene.sh local     the nine open models on the gene pathways items (one GPU job each)
#   bash run_gene.sh judge     the judge model re-checks the open-ended answers (one GPU job)
#   bash run_gene.sh reason    optional: Qwen3 8B and 32B, thinking on and off, on the gene pathways subset
#   bash run_gene.sh report    joins the main build and gene pathways into eval4/ and writes the four-domain report
#   bash run_gene.sh audit     the human audit sheets, drawn from all four domains (250 items, 120 open-ended answers)
#   bash run_gene.sh status    what is on disk and what is still running
#
# Order: census, build, local, judge, report. Wait for each step's jobs (bash run_gene.sh status). Every step can
# be run again: it resumes. EXT_BIG_GPUS=1 runs the 24B to 32B models on one GPU (needed on the debug partition).

set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$ROOT/config.sh"
[[ -n "$PY_MODULE" ]] && command -v module >/dev/null 2>&1 && module load "$PY_MODULE"
export ARA_ROOT
G=genepath
SCR="$ROOT/scripts"; WORK="$ARA_ROOT/work/$G"; RES="$ARA_ROOT/results_full/$G"; LOGS="$ARA_ROOT/logs"
FULL="$ARA_ROOT/full_gene"; EVAL="$ARA_ROOT/eval4"; MFULL="$MAIN_ROOT/full"
WIKI="$ARA_ROOT/cache/wiki"; NAMES="$ARA_ROOT/cache/names"
log () { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }
die () { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }
[[ "$ARA_ROOT" == "$MAIN_ROOT" ]] && die "ARA_ROOT is the main project's folder; this build must write elsewhere"
mkdir -p "$RES" "$FULL" "$LOGS"
read -r C_BR C_IN C_OUT <<< "$GENE_CENSUS"
need_sbatch () { command -v sbatch >/dev/null 2>&1 || die "sbatch not found"; }
ngpu () { local n=1; [[ "$1" =~ (24B|27b|32B|30B) ]] && n=${EXT_BIG_GPUS:-2}; echo "$n"; }

case "${1:-}" in
    census)
        need_sbatch
        [[ -s "$WORK/edges.csv" ]] || die "work/genepath is missing; it was made by the ext pilot (bash run_ext.sh census)"
        cmd="set -e; \
$PY $SCR/chain_census.py --graph $G --work $WORK --out $RES --stage graph --seed $SEED; \
$PY $SCR/chain_census.py --graph $G --work $WORK --out $RES --stage text --seed $SEED --wiki-cache $WIKI --names-cache $NAMES \
--bridges $C_BR --in-per-bridge $C_IN --out-per-bridge $C_OUT --target $TARGET --contact '$CONTACT'; echo CENSUS DONE"
        id=$(sbatch --parsable --account="$ACCOUNT" --partition="$PARTITION" --cpus-per-task=2 --mem=48G --time="$FULL_TIME_CENSUS" \
            --job-name=gene_census --output="$LOGS/gene_census_%j.out" --chdir="$ROOT" --wrap="$cmd") || die "sbatch failed"
        log "submitted the gene pathways census ($C_BR bridges, $C_IN edges in and $C_OUT out per bridge): job $id"
        log "log: $LOGS/gene_census_$id.out (ends with CENSUS DONE). Then: bash run_gene.sh status, bash run_gene.sh build" ;;
    build)
        need_sbatch
        [[ -s "$RES/census_chains.csv" ]] || die "no full census yet; run: bash run_gene.sh census, and wait for it"
        [[ -e "$FULL/.build_pending" ]] && die "a build is still running (or failed: see $LOGS/gene_build_*.out, then rm $FULL/.build_pending)"
        if ls "$FULL"/answers/*.jsonl >/dev/null 2>&1; then
            k=1; while [[ -e "$FULL/before_rebuild_$k" ]]; do k=$((k + 1)); done
            mkdir -p "$FULL/before_rebuild_$k" && mv "$FULL"/items_*.jsonl "$FULL"/answers* "$FULL"/judged_* "$FULL/before_rebuild_$k/" 2>/dev/null
            log "earlier items and answers moved to $FULL/before_rebuild_$k (new items reuse the same ids)"
        fi
        cpu="set -e; \
$PY $SCR/build_items.py --graph $G --work $WORK --census $RES --wiki-cache $WIKI --names-cache $NAMES \
--per-key $FULL_PER_KEY --per-silent $FULL_PER_SILENT --seed $SEED --role-distractors --out $FULL/items_$G.jsonl; \
$PY $SCR/build_hop1_items.py --graph $G --work $WORK --census $RES --wiki-cache $WIKI --names-cache $NAMES --contact '$CONTACT' \
--per-state $FULL_HOP1_PER_STATE --tries $((FULL_HOP1_PER_STATE * 15)) --seed $SEED --out $FULL/items_hop1_$G.jsonl; \
$PY $SCR/resolve_evidence.py --graph $G --work $WORK --items $FULL/items_$G.jsonl --wiki-cache $WIKI --names-cache $NAMES --contact '$CONTACT' --no-pool; \
$PY $SCR/baselines.py --graph $G --work $WORK --items $FULL/items_$G.jsonl $FULL/items_hop1_$G.jsonl --wiki-cache $WIKI --names-cache $NAMES --contact '$CONTACT'; \
$PY $SCR/add_robust.py --items $FULL/items_$G.jsonl --seed $SEED; echo BUILD DONE"
        gpu="set -e; $PY $SCR/dense.py --graph $G --work $WORK --items $FULL/items_$G.jsonl $FULL/items_hop1_$G.jsonl \
--wiki-cache $WIKI --names-cache $NAMES --model $DENSE_MODEL; rm -f $FULL/.build_pending; echo EXTRAS DONE"
        touch "$FULL/.build_pending"
        id1=$(sbatch --parsable --account="$ACCOUNT" --partition="$PARTITION" --cpus-per-task=2 --mem=32G --time="$FULL_TIME_BUILD" \
            --job-name=gene_build --output="$LOGS/gene_build_%j.out" --chdir="$ROOT" --wrap="$cpu") \
            || { rm -f "$FULL/.build_pending"; die "sbatch failed"; }
        id2=$(sbatch --parsable --dependency=afterok:$id1 --account="$ACCOUNT" --partition="$GPU_PARTITION" --gpus-per-node=1 \
            --cpus-per-task=4 --mem=64G --time=03:00:00 --job-name=gene_dense --output="$LOGS/gene_dense_%j.out" \
            --chdir="$ROOT" --wrap="$gpu") || die "sbatch failed for the dense job"
        log "submitted gene_build (job $id1) and gene_dense (job $id2, starts after it)"
        log "logs end with BUILD DONE and EXTRAS DONE. Then: bash run_gene.sh status, bash run_gene.sh local" ;;
    local)
        need_sbatch
        [[ -s "$FULL/items_$G.jsonl" ]] || die "no items yet; run: bash run_gene.sh build"
        [[ -e "$FULL/.build_pending" ]] && die "the build or dense job has not finished (bash run_gene.sh status)"
        grep -q '"rag_dense"' "$FULL/items_$G.jsonl" || die "the dense retriever's passages are missing; see $LOGS/gene_dense_*.out"
        for m in $LOCAL_MODELS; do
            ng=$(ngpu "$m")
            id=$(sbatch --parsable --account="$ACCOUNT" --partition="$GPU_PARTITION" --gpus-per-node=$ng --cpus-per-task=4 \
                --mem=96G --time="$FULL_TIME_MODEL" --job-name="gene_${m##*/}" --output="$LOGS/gene_model_%x_%j.out" --chdir="$ROOT" \
                --wrap="$PY $SCR/pilot_local.py --items '$FULL/items_*.jsonl' --model $m --out $FULL/answers") || die "sbatch failed for $m"
            log "submitted $m: job $id"
        done
        log "when they finish: bash run_gene.sh judge" ;;
    judge)
        need_sbatch
        ls "$FULL"/answers/*.jsonl >/dev/null 2>&1 || die "no answers yet; run the models first"
        ng=$(ngpu "$JUDGE_MODEL")
        id=$(sbatch --parsable --account="$ACCOUNT" --partition="$GPU_PARTITION" --gpus-per-node=$ng --cpus-per-task=4 \
            --mem=96G --time="$FULL_TIME_MODEL" --job-name=gene_judge --output="$LOGS/gene_judge_%j.out" --chdir="$ROOT" \
            --wrap="$PY $SCR/pilot_judge.py --items '$FULL/items_*.jsonl' --answers $FULL/answers --model $JUDGE_MODEL --out $FULL/judged_answers") \
            || die "sbatch failed for the judge"
        log "submitted the judge ($JUDGE_MODEL): job $id. When it finishes: bash run_gene.sh report" ;;
    reason)
        need_sbatch
        [[ -s "$FULL/items_$G.jsonl" ]] || die "no items yet"
        for m in $REASON_MODELS; do
            ng=$(ngpu "$m")
            id=$(sbatch --parsable --account="$ACCOUNT" --partition="$GPU_PARTITION" --gpus-per-node=$ng --cpus-per-task=4 \
                --mem=96G --time="$REASON_TIME" --job-name="gene_reason_${m##*/}" --output="$LOGS/gene_reason_%x_%j.out" --chdir="$ROOT" \
                --wrap="$PY $SCR/pilot_reason.py --items '$FULL/items_*.jsonl' --model $m --out $FULL/answers_reason --engine $REASON_ENGINE --max-think $REASON_MAX_THINK") \
                || die "sbatch failed for $m"
            log "submitted $m (thinking on and off): job $id"
        done ;;
    merge|report)
        ls "$MFULL"/items_*.jsonl >/dev/null 2>&1 || die "no main build items in $MFULL"
        [[ -s "$FULL/items_$G.jsonl" ]] || die "no gene pathways items yet"
        rm -rf "$EVAL.tmp" && mkdir -p "$EVAL.tmp" || die "cannot write $EVAL.tmp"
        for f in "$MFULL"/items_*.jsonl "$FULL"/items_*.jsonl; do ln -s "$f" "$EVAL.tmp/$(basename "$f")"; done
        for d in answers judged_answers answers_reason; do       # one file per model: the main build's lines, then gene's
            mkdir -p "$EVAL.tmp/$d"
            for f in "$MFULL/$d"/*.jsonl "$FULL/$d"/*.jsonl; do
                [[ -e "$f" ]] && cat "$f" >> "$EVAL.tmp/$d/$(basename "$f")"
            done
        done
        rm -rf "$EVAL.old"; [[ -d "$EVAL" ]] && mv "$EVAL" "$EVAL.old"; mv "$EVAL.tmp" "$EVAL"; rm -rf "$EVAL.old"
        log "eval4: $(cat "$EVAL"/items_*.jsonl | wc -l) items in four domains; $(ls "$EVAL"/answers | wc -l) answer files"
        [[ "$1" == merge ]] && exit 0
        "$PY" "$SCR/pilot_eval.py" report --items "$EVAL/items_*.jsonl" --answers "$EVAL/answers" --judged "$EVAL/judged_answers" \
            --out "$EVAL/report_full.txt" > /dev/null || die "report failed"
        "$PY" "$SCR/extra_checks.py" --items "$EVAL/items_*.jsonl" --answers "$EVAL/answers" > "$EVAL/extra_checks.txt" 2>&1
        if ls "$EVAL"/answers_reason/*.jsonl >/dev/null 2>&1; then
            "$PY" "$SCR/reason_report.py" --items "$EVAL/items_*.jsonl" --reason "$EVAL/answers_reason" --answers "$EVAL/answers" \
                --out "$EVAL/reason_report.txt" > /dev/null 2>&1 || log "reason report failed (see: bash run_gene.sh reason)"
        fi
        log "four-domain report: $EVAL/report_full.txt; checks: $EVAL/extra_checks.txt"
        log "headline tables: sed -n '/=== 1. Family-only against silent/,/#####/p' $EVAL/report_full.txt" ;;
    audit)
        [[ -d "$EVAL" ]] || die "run: bash run_gene.sh report first"
        "$PY" "$SCR/make_audit.py" make --items "$EVAL/items_*.jsonl" --answers "$EVAL/answers" --judged "$EVAL/judged_answers" \
            --out "$EVAL/audit" --n-items "${AUDIT_N:-250}" --n-judge 120 --seed "$SEED" ;;
    status)
        echo "--- census (results_full/genepath)"
        if [[ -s "$RES/census.txt" ]]; then sed -n '/=== Summary/,/^network/p' "$RES/census.txt" | sed 's/^/  /'
        else echo "  not finished"; fi
        echo "--- items and answers (full_gene)"
        "$PY" - "$FULL" "$SCR" <<'PYS'
import glob, json, os, sys
from collections import Counter
full, scr = sys.argv[1:3]
sys.path.insert(0, scr)
from pilot_eval import conditions_for
need, ids = 0, set()
for p in sorted(glob.glob(os.path.join(full, "items_*.jsonl"))):
    its = [json.loads(l) for l in open(p, encoding="utf-8")]
    need += sum(len(conditions_for(i)) for i in its)
    ids |= {i["id"] for i in its}
    cells = Counter((i["state_1"][:3] + "/" + i["state_2"][:3]) for i in its if "state_2" in i) or Counter(i.get("state_1", "?")[:3] for i in its)
    ready = "baselines added" if its and "open_correct" in its[0] else "baselines NOT added yet"
    extra = f"dense {sum('rag_dense' in i for i in its)}, robust {sum('robust' in i for i in its)}"
    print(f"  {os.path.basename(p):<28}{len(its):>6} items   {ready}   {extra}   " + " ".join(f"{k} {v}" for k, v in sorted(cells.items())))
print(f"  questions per model: {need:,}")
for p in sorted(glob.glob(os.path.join(full, "answers", "*.jsonl"))):
    n = len({(r["id"], r["cond"]) for r in map(json.loads, open(p, encoding="utf-8")) if r["id"] in ids})
    print(f"  {os.path.basename(p)[:-6]:<40}{n:>8,} answered  {100 * n / max(1, need):5.1f}%")
for p in sorted(glob.glob(os.path.join(full, "judged_answers", "*.jsonl"))):
    print(f"  judge {os.path.basename(p)[:-6]}: {sum(1 for _ in open(p)):,} verdicts")
PYS
        [[ -e "$FULL/.build_pending" ]] && echo "  build or dense job: not finished"
        command -v squeue >/dev/null 2>&1 && { echo "--- jobs"; squeue -u "$USER" -o "%.10i %.28j %.3t %.11M %.11l"; } ;;
    *) sed -n '2,17p' "$0" ;;
esac
