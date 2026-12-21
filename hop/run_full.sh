#!/bin/bash
# The full build, open models only. No API model is called and no key is read.
#
#   bash run_full.sh census    a larger census of each domain, into results_full/ (one SLURM job per domain)
#   bash run_full.sh build     items, first-hop items, resolve evidence and baselines (one SLURM job per domain)
#   bash run_full.sh local     the open models in config.sh, one GPU job each
#   bash run_full.sh judge     an open model re-checks the open-ended answers (one GPU job)
#   bash run_full.sh extras    after the first report: marks the robustness subset and adds the dense and two-step
#                              retrievers' passages (one GPU job); then run `local` and `report` again
#   bash run_full.sh report    the report, with the per-domain tables
#   bash run_full.sh audit     the sheets for the human audit
#   bash run_full.sh rebuild-wikidata   Wikidata again with role-matched distractors (backs up and clears its answers)
#   bash run_full.sh reason    reasoning models (Qwen3 8B and 32B, thinking and not) on a subset of ~1,340 questions
#   bash run_full.sh reason-report   the reasoning models against the nine direct-answer models
#   bash run_full.sh checks    consensus on underdetermined items, Wikidata chains, model size (no jobs)
#   bash run_full.sh status    what is on disk and what is still running
#
# Order: census, build, local, judge, report, audit. Wait for the jobs of one step before the next
# (`bash run_full.sh status` shows them). Every step resumes: run it again after a time limit or a failed job.
# The pilot stays as it is: this writes to results_full/ and full/ only.

set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$ROOT/config.sh"
export ARA_ROOT RES_NAME=results_full PILOT_NAME=full PILOT_ANSWERS=answers PILOT_MODELS="" MAIN_POOL=0
export PILOT_PER_KEY="$FULL_PER_KEY" PILOT_PER_SILENT="$FULL_PER_SILENT"
export HOP1_PER_STATE="$FULL_HOP1_PER_STATE" HOP1_TRIES=$((FULL_HOP1_PER_STATE * 15))
export LOCAL_TIME="$FULL_TIME_MODEL" TIME_TEXT="$FULL_TIME_CENSUS" TIME_WIKIDATA="$FULL_TIME_CENSUS" CENSUS_MEM=48G
FULL="$ARA_ROOT/full"; RES="$ARA_ROOT/results_full"; LOGS="$ARA_ROOT/logs"
mkdir -p "$FULL" "$LOGS"
log () { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }
die () { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }

case "${1:-}" in
    census)
        for g in primekg globi wikidata; do
            case "$g" in primekg) set_="$FULL_PRIMEKG" ;; globi) set_="$FULL_GLOBI" ;; *) set_="$FULL_WIKIDATA" ;; esac
            read -r b i o <<< "$set_"
            pairs=""; [[ "$g" == globi ]] && pairs="feedsOn>feedsOn"
            [[ -s "$ARA_ROOT/work/$g/edges.csv" ]] || { log "work/$g is missing; run the pilot census for $g first. Skipped."; continue; }
            log "$g: up to $b bridges, $i edges in and $o out per bridge"
            GRAPHS_TO_RUN="$g" BRIDGES="$b" IN_PER_BRIDGE="$i" OUT_PER_BRIDGE="$o" CENSUS_PAIRS="$pairs" \
                bash "$ROOT/run_census.sh" graph > "$LOGS/full_graph_$g.txt" 2>&1 || log "graph census failed for $g (see $LOGS/full_graph_$g.txt)"
            GRAPHS_TO_RUN="$g" BRIDGES="$b" IN_PER_BRIDGE="$i" OUT_PER_BRIDGE="$o" CENSUS_PAIRS="$pairs" \
                bash "$ROOT/run_census.sh" text
        done
        log "when the census jobs finish: bash run_full.sh build" ;;
    build)
        for g in primekg globi wikidata; do
            [[ -s "$RES/$g/census_chains.csv" ]] || { log "no full census for $g yet; skipped"; continue; }
            if ! command -v sbatch >/dev/null 2>&1 || [[ "${BUILD_LOCAL:-0}" == 1 ]]; then
                for st in build hop1 resolve baselines; do ONLY_GRAPH="$g" bash "$ROOT/run_pilot.sh" "$st" || die "$st failed for $g"; done
                continue
            fi
            id=$(sbatch --parsable --account="$ACCOUNT" --partition="$PARTITION" --cpus-per-task=2 --mem=32G \
                --time="$FULL_TIME_BUILD" --job-name="build_$g" --output="$LOGS/build_${g}_%j.out" --chdir="$ROOT" \
                --wrap="for st in build hop1 resolve baselines; do ONLY_GRAPH=$g bash $ROOT/run_pilot.sh \$st || exit 1; done; echo BUILD DONE $g") \
                || die "sbatch failed for $g"
            log "submitted build_$g: job $id   (log: $LOGS/build_${g}_$id.out)"
        done
        log "when the build jobs finish: bash run_full.sh status, then bash run_full.sh local" ;;
    local)
        ls "$FULL"/items_*.jsonl >/dev/null 2>&1 || die "no items in $FULL; run: bash run_full.sh build"
        for g in primekg globi wikidata; do
            [[ -s "$FULL/items_$g.jsonl" ]] && ! grep -q '"open_correct"' "$FULL/items_$g.jsonl" \
                && die "the baselines step has not finished for $g (its build job is still running or failed); see $LOGS/build_${g}_*.out"
        done
        [[ -e "$FULL/.extras_pending" ]] && die "the extras job (dense retriever) has not finished; wait for it (bash run_full.sh status)"
        bash "$ROOT/run_pilot.sh" local | grep -v "run_pilot.sh report"
        log "when they finish: bash run_full.sh judge (only if new open-ended answers were added), then bash run_full.sh report" ;;
    extras)
        ls "$FULL"/items_*.jsonl >/dev/null 2>&1 || die "no items in $FULL; run: bash run_full.sh build"
        [[ -e "$FULL/.extras_pending" ]] && die "an extras job is already running (or failed: see $LOGS/extras_*.out, then rm $FULL/.extras_pending)"
        if [[ ! -d "$FULL/items_before_extras" ]]; then
            mkdir -p "$FULL/items_before_extras" && cp "$FULL"/items_*.jsonl "$FULL/items_before_extras/" || die "could not copy the items"
            log "copied the items to $FULL/items_before_extras"
        fi
        log "marking the robustness subset"
        "$PY" "$ROOT/scripts/add_robust.py" --items "$FULL/items_primekg.jsonl" "$FULL/items_globi.jsonl" "$FULL/items_wikidata.jsonl" \
            --seed "$SEED" || die "marking failed"
        cmd="for g in primekg globi wikidata; do [ -s $FULL/items_\$g.jsonl ] || continue; $PY $ROOT/scripts/dense.py --graph \$g --work $ARA_ROOT/work/\$g --items $FULL/items_\$g.jsonl $FULL/items_hop1_\$g.jsonl --wiki-cache $ARA_ROOT/cache/wiki --names-cache $ARA_ROOT/cache/names --model $DENSE_MODEL || exit 1; done; rm -f $FULL/.extras_pending; echo EXTRAS DONE"
        touch "$FULL/.extras_pending"
        if ! command -v sbatch >/dev/null 2>&1 || [[ "${BUILD_LOCAL:-0}" == 1 ]]; then
            bash -c "$cmd" || die "the dense retriever failed"
        else
            id=$(sbatch --parsable --account="$ACCOUNT" --partition="$GPU_PARTITION" --gpus-per-node=1 --cpus-per-task=4 --mem=64G \
                --time=03:00:00 --job-name=extras_full --output="$LOGS/extras_%j.out" --chdir="$ROOT" --wrap="$cmd") \
                || { rm -f "$FULL/.extras_pending"; die "sbatch failed"; }
            log "submitted extras_full: job $id   (log: $LOGS/extras_$id.out, ends with EXTRAS DONE)"
            log "when it finishes: bash run_full.sh local, then bash run_full.sh report"
        fi ;;
    judge)  bash "$ROOT/run_pilot.sh" judge; log "when it finishes: bash run_full.sh report" ;;
    report) bash "$ROOT/run_pilot.sh" report > /dev/null; log "report: $FULL/pilot_report_answers.txt" ;;
    audit)  bash "$ROOT/run_pilot.sh" audit ;;
    rebuild-wikidata)
        # Wikidata again with role-matched distractors. Its old items, answers and verdicts are kept in a backup and
        # taken out of the live files, because the rebuilt items reuse the same ids.
        [[ -e "$FULL/.extras_pending" ]] && die "a build or extras job is still running (or failed: see $LOGS, then rm $FULL/.extras_pending)"
        B="$FULL/before_wikidata_rebuild"
        if [[ ! -d "$B" ]]; then
            mkdir -p "$B" && cp "$FULL"/items_wikidata.jsonl "$FULL"/items_hop1_wikidata.jsonl "$B/" \
                && cp -r "$FULL/answers" "$FULL/judged_answers" "$B/" || die "backup failed"
            log "backed up the Wikidata items, all answers and all verdicts to $B"
        fi
        "$PY" - "$B" "$FULL" <<'PYS' || die "could not take the old Wikidata answers out"
import glob, json, os, sys
b, full = sys.argv[1:3]
ids = {json.loads(l)["id"] for f in ("items_wikidata.jsonl", "items_hop1_wikidata.jsonl") for l in open(os.path.join(b, f), encoding="utf-8")}
for d in ("answers", "judged_answers"):
    for p in glob.glob(os.path.join(full, d, "*.jsonl")):
        keep = [l for l in open(p, encoding="utf-8") if json.loads(l)["id"] not in ids]
        open(p + ".tmp", "w", encoding="utf-8").writelines(keep); os.replace(p + ".tmp", p)
print(f"took the answers and verdicts of {len(ids):,} old Wikidata items out of the live files")
PYS
        touch "$FULL/.extras_pending"
        cpu="for st in build hop1 resolve baselines; do ONLY_GRAPH=wikidata bash $ROOT/run_pilot.sh \$st || exit 1; done; $PY $ROOT/scripts/add_robust.py --items $FULL/items_wikidata.jsonl --seed $SEED || exit 1; echo REBUILD DONE"
        gpu="$PY $ROOT/scripts/dense.py --graph wikidata --work $ARA_ROOT/work/wikidata --items $FULL/items_wikidata.jsonl $FULL/items_hop1_wikidata.jsonl --wiki-cache $ARA_ROOT/cache/wiki --names-cache $ARA_ROOT/cache/names --model $DENSE_MODEL || exit 1; rm -f $FULL/.extras_pending; echo EXTRAS DONE"
        id1=$(sbatch --parsable --account="$ACCOUNT" --partition="$PARTITION" --cpus-per-task=2 --mem=32G --time="$FULL_TIME_BUILD" \
            --job-name=rebuild_wikidata --output="$LOGS/rebuild_wikidata_%j.out" --chdir="$ROOT" --wrap="$cpu") || { rm -f "$FULL/.extras_pending"; die "sbatch failed"; }
        id2=$(sbatch --parsable --dependency=afterok:$id1 --account="$ACCOUNT" --partition="$GPU_PARTITION" --gpus-per-node=1 \
            --cpus-per-task=4 --mem=64G --time=03:00:00 --job-name=dense_wikidata --output="$LOGS/dense_wikidata_%j.out" \
            --chdir="$ROOT" --wrap="$gpu") || die "sbatch failed for the dense job"
        log "submitted rebuild_wikidata (job $id1) and dense_wikidata (job $id2, starts after it)"
        log "when both finish: bash run_full.sh status (Wikidata shows dense and robust counts), then local, judge, report" ;;
    reason)
        ls "$FULL"/items_*.jsonl >/dev/null 2>&1 || die "no items in $FULL"
        for m in $REASON_MODELS; do
            ng=1; [[ "$m" =~ (24B|27b|32B|30B) ]] && ng=2
            id=$(sbatch --parsable --account="$ACCOUNT" --partition="$GPU_PARTITION" --gpus-per-node=$ng --cpus-per-task=4 \
                --mem=96G --time="$REASON_TIME" --job-name="reason_${m##*/}" --output="$LOGS/reason_%x_%j.out" --chdir="$ROOT" \
                --wrap="$PY $ROOT/scripts/pilot_reason.py --items '$FULL/items_*.jsonl' --model $m --out $FULL/answers_reason --engine $REASON_ENGINE --max-think $REASON_MAX_THINK") \
                || die "sbatch failed for $m"
            log "submitted $m (thinking and not): job $id"
        done
        log "when they finish: bash run_full.sh reason-report" ;;
    reason-report)
        "$PY" "$ROOT/scripts/reason_report.py" --items "$FULL/items_*.jsonl" --reason "$FULL/answers_reason" \
            --answers "$FULL/answers" --out "$FULL/reason_report.txt" ;;
    checks) "$PY" "$ROOT/scripts/extra_checks.py" --items "$FULL/items_*.jsonl" --answers "$FULL/answers" | tee "$FULL/extra_checks.txt" ;;
    status)
        echo "--- census (results_full)"
        for g in primekg globi wikidata; do
            if [[ -s "$RES/$g/census_chains.csv" ]]; then
                printf '  %-9s done: %s chains measured\n' "$g" "$(($(wc -l < "$RES/$g/census_chains.csv") - 1))"
            else
                printf '  %-9s not finished\n' "$g"
            fi
        done
        echo "--- items and answers (full)"
        "$PY" - "$FULL" "$ROOT/scripts" <<'PYS'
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
    cells = Counter((i["state_1"][:3] + "/" + i["state_2"][:3]) for i in its)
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
        [[ -e "$FULL/.extras_pending" ]] && echo "  extras job: not finished"
        command -v squeue >/dev/null 2>&1 && { echo "--- jobs"; squeue -u "$USER" -o "%.10i %.28j %.3t %.11M %.11l"; } ;;
    *) sed -n '2,21p' "$0" ;;
esac
