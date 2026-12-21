#!/bin/bash
# Pilot of five more domains, apart from the main project. Everything is written under $ARA_ROOT
# (${VAGUE_SCRATCH}/ara_ext); the main project's folders are only read.
#
#   bash run_ext.sh setup     folders, shared caches, and the downloads (ATT&CK, Reactome, GO, HGNC); finds PrimeKG kg.csv
#   bash run_ext.sh census    one CPU job per domain: build its graph, then the census; one more job for the abstracts probe
#   bash run_ext.sh status    census verdicts, item counts, answers, running jobs
#   bash run_ext.sh build     one CPU job per domain that has a census: pilot items, first-hop items, lookup, baselines
#   bash run_ext.sh local     the nine open models on the pilot items (one GPU job each)
#   bash run_ext.sh report    report, per-domain drops, and checks: $ARA_ROOT/pilot/report.txt
#
# Domains (EXT_DOMAINS in config.sh): cyber (MITRE ATT&CK), genepath (PrimeKG + Reactome + GO + HGNC),
# corporate, scholar, chem (Wikidata). The scholarly abstracts probe (OpenAlex) runs with the census.
# Run the steps in order and wait for each step's jobs (bash run_ext.sh status). Every step can be run again.
# EXT_REDO=1 keeps a domain's earlier census as <domain>_runN and starts it afresh; EXT_WD_CHAINS picks Wikidata
# chains (e.g. "corp6,corp7"); EXT_WD_DEPTH=1 lets the census climb one family level instead of two.

set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$ROOT/config.sh"
export ARA_ROOT
SCR="$ROOT/scripts"; DATA="$ARA_ROOT/data"; WORK="$ARA_ROOT/work"; RES="$ARA_ROOT/results"; LOGS="$ARA_ROOT/logs"
PILOT="$ARA_ROOT/pilot"; WIKI="$ARA_ROOT/cache/wiki"; NAMES="$ARA_ROOT/cache/names"; SPARQL="$ARA_ROOT/cache/sparql"
log () { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }
die () { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }
[[ "$ARA_ROOT" == "$MAIN_ROOT" ]] && die "ARA_ROOT is the main project's folder; the extension pilot must write elsewhere"
mkdir -p "$DATA" "$WORK" "$RES" "$LOGS" "$PILOT" "$ARA_ROOT/cache"
read -r C_BR C_IN C_OUT <<< "$EXT_CENSUS"

fetch () {   # url file
    [[ -s "$2" ]] && return 0
    log "downloading $(basename "$2")"
    curl -fsSL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2" || { rm -f "$2.part"; log "could not download $1"; return 1; }
}

find_kg () {
    local f
    for f in "${KG_CSV:-}" "$MAIN_ROOT/data/kg.csv" "$MAIN_ROOT/data/primekg/kg.csv"; do [[ -n "$f" && -s "$f" ]] && { echo "$f"; return; }; done
    find "$MAIN_ROOT/data" "$PAGE_DIR" "$AUX_DIR" -maxdepth 4 -name kg.csv -size +100M 2>/dev/null | head -n 1
}

prep_cmd () {   # the commands that build one domain's graph, for a job
    local g="$1"
    case "$g" in
        cyber) echo "$PY $SCR/prep_cyber.py --stix $DATA/enterprise-attack.json --out $WORK/cyber --cache $ARA_ROOT/cache/cyber_api" ;;
        genepath)
            local kg; kg="$(find_kg)"
            [[ -n "$kg" ]] || { echo "echo 'no PrimeKG kg.csv found: set KG_CSV'; exit 1"; return; }
            echo "$PY $SCR/prep_genepath.py --kg $kg --reactome-names $DATA/ReactomePathways.txt --reactome-relations $DATA/ReactomePathwaysRelation.txt --go $DATA/go-basic.obo --hgnc $DATA/hgnc_complete_set.txt --out $WORK/genepath" ;;
        corporate|scholar|chem)
            echo "$PY $SCR/prep_wikidata.py --chain-set $g --out $WORK/$g --cache $SPARQL --bridges $EXT_WD_BRIDGES --contact '$CONTACT' --depth ${EXT_WD_DEPTH:-2} ${EXT_WD_CHAINS:+--chains $EXT_WD_CHAINS}" ;;
    esac
}

case "${1:-}" in
    setup)
        if [[ "$EXT_SHARED_CACHE" == 1 ]]; then
            for c in wiki names sparql; do
                if [[ -d "$MAIN_ROOT/cache/$c" && ! -e "$ARA_ROOT/cache/$c" ]]; then
                    ln -s "$MAIN_ROOT/cache/$c" "$ARA_ROOT/cache/$c" && log "cache/$c -> the main project's cache (pages are only added)"
                fi
            done
        fi
        mkdir -p "$WIKI" "$NAMES" "$SPARQL" 2>/dev/null
        fetch "$ATTACK_URL" "$DATA/enterprise-attack.json"
        fetch "$REACTOME_NAMES_URL" "$DATA/ReactomePathways.txt"
        fetch "$REACTOME_REL_URL" "$DATA/ReactomePathwaysRelation.txt"
        fetch "$GO_URL" "$DATA/go-basic.obo"
        fetch "$HGNC_URL" "$DATA/hgnc_complete_set.txt" || log "HGNC is optional: without it genes have no family"
        kg="$(find_kg)"; [[ -n "$kg" ]] && log "PrimeKG: $kg" || log "PrimeKG kg.csv not found: set KG_CSV=/path/to/kg.csv for genepath"
        log "inputs in $DATA:"; ls -la "$DATA" ;;
    census)
        command -v sbatch >/dev/null 2>&1 || die "sbatch not found"
        for g in $EXT_DOMAINS; do
            if [[ "${EXT_REDO:-0}" == 1 ]]; then         # keep the earlier run, start this domain afresh
                k=1; while [[ -e "$RES/${g}_run$k" ]]; do k=$((k + 1)); done
                [[ -d "$RES/$g" ]] && mv "$RES/$g" "$RES/${g}_run$k"
                [[ -d "$WORK/$g" ]] && mv "$WORK/$g" "$WORK/${g}_run$k"
                log "$g: earlier census kept as ${g}_run$k"
            fi
            cmd="set -e; [ -s $WORK/$g/edges.csv ] || { $(prep_cmd "$g"); }; \
$PY $SCR/chain_census.py --graph $g --work $WORK/$g --out $RES/$g --stage graph --seed $SEED; \
$PY $SCR/chain_census.py --graph $g --work $WORK/$g --out $RES/$g --stage text --seed $SEED --wiki-cache $WIKI --names-cache $NAMES \
--bridges $C_BR --in-per-bridge $C_IN --out-per-bridge $C_OUT --target $TARGET --contact '$CONTACT'; echo CENSUS DONE $g"
            id=$(sbatch --parsable --account="$ACCOUNT" --partition="$PARTITION" --cpus-per-task=2 --mem=32G --time="$EXT_TIME_PREP" \
                --job-name="ext_census_$g" --output="$LOGS/census_${g}_%j.out" --chdir="$ROOT" --wrap="$cmd") || die "sbatch failed for $g"
            log "submitted the census of $g: job $id   (log: $LOGS/census_${g}_$id.out)"
        done
        [[ "${EXT_SKIP_ABSTRACTS:-0}" == 1 ]] && exit 0
        id=$(sbatch --parsable --account="$ACCOUNT" --partition="$PARTITION" --cpus-per-task=1 --mem=4G --time=04:00:00 \
            --job-name=ext_abstracts --output="$LOGS/abstracts_%j.out" --chdir="$ROOT" \
            --wrap="$PY $SCR/openalex_probe.py --out $RES/scholar_abstracts --cache $ARA_ROOT/cache/openalex") || die "sbatch failed"
        log "submitted the abstracts probe: job $id" ;;
    status)
        echo "--- census (projected buildable chains per cell, and the gate)"
        for g in $EXT_DOMAINS; do
            f="$RES/$g/census.txt"
            if [[ -s "$f" ]]; then
                echo "  $g"; sed -n '/=== Summary/,/^network/p' "$f" | sed 's/^/    /'
            else
                echo "  $g: not finished"
            fi
        done
        [[ -s "$RES/scholar_abstracts/abstracts.txt" ]] && { echo "--- abstracts probe"; sed -n '1,8p' "$RES/scholar_abstracts/abstracts.txt"; }
        echo "--- pilot items and answers"
        for f in "$PILOT"/items_*.jsonl; do [[ -e "$f" ]] && printf '  %-30s %6s items\n' "$(basename "$f")" "$(wc -l < "$f")"; done
        for f in "$PILOT"/answers/*.jsonl; do [[ -e "$f" ]] && printf '  %-40s %8s answers\n' "$(basename "$f" .jsonl)" "$(wc -l < "$f")"; done
        command -v squeue >/dev/null 2>&1 && { echo "--- jobs"; squeue -u "$USER" -o "%.10i %.28j %.3t %.11M %.11l"; } ;;
    build)
        for g in $EXT_DOMAINS; do
            [[ -s "$RES/$g/census_chains.csv" ]] || { log "no census for $g; skipped"; continue; }
            cmd="set -e; \
$PY $SCR/build_items.py --graph $g --work $WORK/$g --census $RES/$g --wiki-cache $WIKI --names-cache $NAMES \
--per-key $EXT_PER_KEY --per-silent $EXT_PER_SILENT --seed $SEED --role-distractors --out $PILOT/items_$g.jsonl; \
$PY $SCR/build_hop1_items.py --graph $g --work $WORK/$g --census $RES/$g --wiki-cache $WIKI --names-cache $NAMES --contact '$CONTACT' \
--per-state $EXT_HOP1_PER_STATE --tries $((EXT_HOP1_PER_STATE * 15)) --seed $SEED --out $PILOT/items_hop1_$g.jsonl; \
$PY $SCR/resolve_evidence.py --graph $g --work $WORK/$g --items $PILOT/items_$g.jsonl --wiki-cache $WIKI --names-cache $NAMES --contact '$CONTACT' --no-pool; \
$PY $SCR/baselines.py --graph $g --work $WORK/$g --items $PILOT/items_$g.jsonl $PILOT/items_hop1_$g.jsonl --wiki-cache $WIKI --names-cache $NAMES --contact '$CONTACT'; \
echo BUILD DONE $g"
            id=$(sbatch --parsable --account="$ACCOUNT" --partition="$PARTITION" --cpus-per-task=2 --mem=32G --time="$EXT_TIME_PREP" \
                --job-name="ext_build_$g" --output="$LOGS/build_${g}_%j.out" --chdir="$ROOT" --wrap="$cmd") || die "sbatch failed for $g"
            log "submitted the build of $g: job $id"
        done ;;
    local)
        ls "$PILOT"/items_*.jsonl >/dev/null 2>&1 || die "no pilot items; run: bash run_ext.sh build"
        for f in "$PILOT"/items_*.jsonl; do
            [[ "$f" == *hop1* ]] && continue
            grep -q '"open_correct"' "$f" || die "the build of $(basename "$f" .jsonl) has not finished (no baselines yet)"
        done
        for m in $LOCAL_MODELS; do
            ng=1; [[ "$m" =~ (24B|27b|32B) ]] && ng=${EXT_BIG_GPUS:-2}
            id=$(sbatch --parsable --account="$ACCOUNT" --partition="$GPU_PARTITION" --gpus-per-node=$ng --cpus-per-task=4 \
                --mem=96G --time="$EXT_TIME_MODEL" --job-name="ext_${m##*/}" --output="$LOGS/model_%x_%j.out" --chdir="$ROOT" \
                --wrap="$PY $SCR/pilot_local.py --items '$PILOT/items_*.jsonl' --model $m --out $PILOT/answers") || die "sbatch failed for $m"
            log "submitted $m: job $id"
        done ;;
    report)
        "$PY" "$SCR/pilot_eval.py" report --items "$PILOT/items_*.jsonl" --answers "$PILOT/answers" --out "$PILOT/report_full.txt" > /dev/null
        {
            echo "# Extension pilot: $(date '+%Y-%m-%d %H:%M')"
            for g in $EXT_DOMAINS; do
                [[ -s "$RES/$g/census.txt" ]] && { echo; echo "## census: $g"; sed -n '/=== Summary/,/^network/p' "$RES/$g/census.txt"; }
            done
            [[ -s "$RES/scholar_abstracts/abstracts.txt" ]] && { echo; cat "$RES/scholar_abstracts/abstracts.txt"; }
            echo; sed -n '/=== The same drops by domain/,/=== Judge/p' "$PILOT/report_full.txt"
            echo; sed -n '/=== 1. Family-only against silent/,/=== 2. Knowledge control/p' "$PILOT/report_full.txt"
            echo; "$PY" "$SCR/extra_checks.py" --items "$PILOT/items_*.jsonl" --answers "$PILOT/answers"
        } > "$PILOT/report.txt" 2>&1
        log "report: $PILOT/report.txt (all tables: $PILOT/report_full.txt)" ;;
    *) sed -n '2,18p' "$0" ;;
esac
