#!/bin/bash
# The pilot: about 100 items per domain, three conditions, a few models, one signal table.
#
#   bash run_pilot.sh census    rebuild PrimeKG with drug classes and run its census again (one SLURM job)
#   bash run_pilot.sh build     make the items from the census results of all three domains (a minute, no network)
#   bash run_pilot.sh eval      ask the models (needs the API key file named in config.sh)
#   bash run_pilot.sh hop1      build the first-hop items (options from sibling bridges; fetches sibling pages)
#   bash run_pilot.sh agent     the tool-using agent (the model chooses OPEN, EXPAND or ANSWER) on the API models
#   bash run_pilot.sh baselines add the retriever's passages, the lookup pipeline's passages and open-ended scoring keys
#   bash run_pilot.sh resolve   look up the candidates' pages for resolvable items (adds the resolve condition)
#   bash run_pilot.sh local     run the open models in config.sh, one GPU job each
#   bash run_pilot.sh judge     an open model re-checks the open-ended answers that name matching did not accept (one GPU job)
#   bash run_pilot.sh audit     write the sheets for the human audit
#   bash run_pilot.sh report    print the signal table
#   bash run_pilot.sh test      ask each model 12 questions first, to check the names and the key
#
# Order: census, wait for its job, then build, test, eval, report.  `build` works without `census`; the disease
# -> drug chains are then simply absent.

set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$ROOT/config.sh"
[[ -n "$PY_MODULE" ]] && command -v module >/dev/null 2>&1 && module load "$PY_MODULE"
WORK="$ARA_ROOT/work"; RES="$ARA_ROOT/$RES_NAME"; PILOT="$ARA_ROOT/${PILOT_NAME:-pilot}"; SCR="$ROOT/scripts"
mkdir -p "$PILOT"
log () { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }
die () { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }
ITEMS="$PILOT/items_*.jsonl"
ANS="${PILOT_ANSWERS:-answers2}"      # answers under the second instruction; the first run stays in answers/
JUDGED="$PILOT/judged_$ANS"
GRAPHS="${ONLY_GRAPH:-primekg globi wikidata}"

case "${1:-}" in
    census)
        [[ -d "$WORK/primekg" ]] && { rm -rf "$WORK/primekg_before_drug_classes"; mv "$WORK/primekg" "$WORK/primekg_before_drug_classes"; }
        [[ -d "$RES/primekg" ]] && { rm -rf "$RES/primekg_run1"; cp -r "$RES/primekg" "$RES/primekg_run1"; }
        GRAPHS_TO_RUN=primekg bash "$ROOT/run_census.sh" prepare || die "PrimeKG preparation failed"
        GRAPHS_TO_RUN=primekg bash "$ROOT/run_census.sh" graph
        FORCE=1 GRAPHS_TO_RUN=primekg bash "$ROOT/run_census.sh" text ;;
    build)
        for g in $GRAPHS; do
            [[ -s "$RES/$g/census_chains.csv" ]] || { log "no census for $g; skipped"; continue; }
            pairs=""; [[ "$g" == globi ]] && pairs="feedsOn -> feedsOn"
            log "items for $g"
            "$PY" "$SCR/build_items.py" --graph "$g" --work "$WORK/$g" --census "$RES/$g" --pairs "$pairs" \
                --wiki-cache "$ARA_ROOT/cache/wiki" --names-cache "$ARA_ROOT/cache/names" \
                --per-key "$PILOT_PER_KEY" --per-silent "$PILOT_PER_SILENT" --seed "$SEED" \
                $([[ "$g" == wikidata && "${ROLE_DISTRACTORS:-1}" == 1 ]] && echo --role-distractors) \
                --out "$PILOT/items_$g.jsonl" || die "item building failed for $g"
        done ;;
    test|eval)
        [[ -f "$PILOT_KEYS" ]] && source "$PILOT_KEYS"
        [[ -n "$PILOT_MODELS" ]] || { log "PILOT_MODELS is empty: no API model is asked"; exit 0; }
        lim=(); [[ "$1" == test ]] && lim=(--limit 12)
        for m in $PILOT_MODELS; do
            "$PY" "$SCR/pilot_eval.py" run --items "$ITEMS" --model "$m" --out "$PILOT/$ANS" \
                --base-url "$PILOT_BASE_URL" --reasoning "$PILOT_REASONING" "${lim[@]}" || die "model $m failed"
        done
        [[ "$1" == test ]] && { log "replies so far:"; tail -n 3 "$PILOT/$ANS"/*.jsonl; } ;;
    hop1)
        for g in $GRAPHS; do
            [[ -s "$RES/$g/census_chains.csv" ]] || continue
            pairs=""; [[ "$g" == globi ]] && pairs="feedsOn -> feedsOn"
            "$PY" "$SCR/build_hop1_items.py" --graph "$g" --work "$WORK/$g" --census "$RES/$g" --pairs "$pairs" \
                --wiki-cache "$ARA_ROOT/cache/wiki" --names-cache "$ARA_ROOT/cache/names" --contact "$CONTACT" \
                --per-state "$HOP1_PER_STATE" --tries "$HOP1_TRIES" --seed "$SEED" --out "$PILOT/items_hop1_$g.jsonl" || die "first-hop items failed for $g"
        done ;;
    agent)
        [[ -f "$PILOT_KEYS" ]] && source "$PILOT_KEYS"
        [[ -n "$PILOT_MODELS" ]] || { log "PILOT_MODELS is empty: no API model is asked"; exit 0; }
        lim=(); [[ -n "${AGENT_LIMIT:-}" ]] && lim=(--limit "$AGENT_LIMIT")
        for m in $PILOT_MODELS; do
            "$PY" "$SCR/pilot_agent.py" --items "$ITEMS" --model "$m" --out "$PILOT/$ANS" --work-root "$WORK" \
                --wiki-cache "$ARA_ROOT/cache/wiki" --names-cache "$ARA_ROOT/cache/names" --base-url "$PILOT_BASE_URL" \
                --reasoning "$PILOT_REASONING" --contact "$CONTACT" "${lim[@]}" || die "agent failed for $m"
        done ;;
    baselines)
        for g in $GRAPHS; do
            [[ -s "$PILOT/items_$g.jsonl" ]] || continue
            "$PY" "$SCR/baselines.py" --graph "$g" --work "$WORK/$g" --items "$PILOT/items_$g.jsonl" "$PILOT/items_hop1_$g.jsonl" \
                --wiki-cache "$ARA_ROOT/cache/wiki" --names-cache "$ARA_ROOT/cache/names" --contact "$CONTACT" \
                || die "baselines failed for $g"
        done ;;
    resolve)
        for g in $GRAPHS; do
            [[ -s "$PILOT/items_$g.jsonl" ]] || continue
            "$PY" "$SCR/resolve_evidence.py" --graph "$g" --work "$WORK/$g" --items "$PILOT/items_$g.jsonl" \
                --wiki-cache "$ARA_ROOT/cache/wiki" --names-cache "$ARA_ROOT/cache/names" --contact "$CONTACT" \
                $([[ "$MAIN_POOL" == 1 ]] || echo --no-pool) || die "resolve evidence failed for $g"
        done ;;
    local)
        mkdir -p "$ARA_ROOT/logs"
        for m in $LOCAL_MODELS; do
            ng=1; [[ "$m" =~ (24B|27b|32B) ]] && ng=2          # the largest models get two GPUs
            id=$(sbatch --parsable --account="$ACCOUNT" --partition="$GPU_PARTITION" --gpus-per-node=$ng --cpus-per-task=4 \
                --mem=96G --time="$LOCAL_TIME" --job-name="pilot_${m##*/}" --output="$ARA_ROOT/logs/pilot_%x_%j.out" \
                --chdir="$ROOT" --wrap="$PY $SCR/pilot_local.py --items '$ITEMS' --model $m --out $PILOT/$ANS") \
                || die "sbatch failed for $m"
            log "submitted $m: job $id"
        done
        log "when they finish: bash run_pilot.sh report" ;;
    judge)
        mkdir -p "$ARA_ROOT/logs"
        ls "$PILOT/$ANS"/*.jsonl >/dev/null 2>&1 || die "no answers in $PILOT/$ANS yet; run the models first"
        ng=1; [[ "$JUDGE_MODEL" =~ (24B|27b|32B) ]] && ng=2
        id=$(sbatch --parsable --account="$ACCOUNT" --partition="$GPU_PARTITION" --gpus-per-node=$ng --cpus-per-task=4 \
            --mem=96G --time="$LOCAL_TIME" --job-name="judge_${PILOT##*/}" --output="$ARA_ROOT/logs/judge_%x_%j.out" \
            --chdir="$ROOT" --wrap="$PY $SCR/pilot_judge.py --items '$ITEMS' --answers $PILOT/$ANS --model $JUDGE_MODEL --out $JUDGED") \
            || die "sbatch failed for the judge"
        log "submitted the judge ($JUDGE_MODEL): job $id" ;;
    audit)
        "$PY" "$SCR/make_audit.py" make --items "$ITEMS" --answers "$PILOT/$ANS" --judged "$JUDGED" --out "$PILOT/audit" --seed "$SEED" ;;
    report)
        "$PY" "$SCR/pilot_eval.py" report --items "$ITEMS" --answers "$PILOT/$ANS" --judged "$JUDGED" --out "$PILOT/pilot_report_$ANS.txt"
        log "wrote $PILOT/pilot_report_$ANS.txt" ;;
    *) sed -n '2,19p' "$0" ;;
esac
