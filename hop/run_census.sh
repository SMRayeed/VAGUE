#!/bin/bash
# The chain census: how many two-hop chains fall in each cell of the grid, per graph. No GPU.
#
#   bash run_census.sh prepare    find or download the inputs, write work/<graph>/, copy VAGUE-Page's page caches
#   bash run_census.sh graph      chains per relation pair, from the graphs alone (seconds, no network)
#   bash run_census.sh text       fetch pages and label both hops; one SLURM job per graph
#   bash run_census.sh report     join everything into results/census_report.txt
#   bash run_census.sh status     what exists so far
#
#   bash run_census.sh all             prepare, graph, text, and a report job after the text jobs
#   FORCE=1 bash run_census.sh text    label again a graph whose text census already exists
#   bash run_census.sh --local text    run the text stage in this shell instead of SLURM
#   bash run_census.sh --smoke all     offline test on made-up data (a minute, no network)
#
# Settings are in config.sh. Every step skips what is already on disk, so a rerun resumes.

set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="slurm"; SMOKE=0; ONE=""; ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --local) MODE="local" ;;
        --smoke) SMOKE=1; MODE="local" ;;
        --one)   ONE="$2"; shift ;;
        -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
        *) ARGS+=("$1") ;;
    esac
    shift
done
CMD="${ARGS[0]:-}"
[[ -z "$CMD" && -z "$ONE" ]] && { sed -n '2,16p' "$0"; exit 0; }
if [[ "$SMOKE" == "1" ]]; then ARA_ROOT="$ROOT/smoke"; GRAPHS_TO_RUN="fixture"; fi
# shellcheck disable=SC1091
source "$ROOT/config.sh"
[[ -n "$PY_MODULE" ]] && command -v module >/dev/null 2>&1 && module load "$PY_MODULE"
command -v sbatch >/dev/null 2>&1 || MODE="local"

DATA="$ARA_ROOT/data"; WORK="$ARA_ROOT/work"; RES="$ARA_ROOT/$RES_NAME"; LOGS="$ARA_ROOT/logs"
WIKI="$ARA_ROOT/cache/wiki"; NAMES="$ARA_ROOT/cache/names"; SCR="$ROOT/scripts"
mkdir -p "$DATA" "$WORK" "$RES" "$LOGS" "$WIKI" "$NAMES"

log ()  { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }
warn () { printf '[%s] WARNING: %s\n' "$(date '+%H:%M:%S')" "$*" >&2; }
die ()  { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }
have () { local f; for f in "$@"; do [[ -s "$f" ]] || return 1; done; return 0; }

# input NAME URL [explicit path] [more places to look]...  -> prints the path; downloads only as a last resort
input () {
    local name="$1" url="$2"; shift 2
    local p
    for p in "$@" "$DATA/$name" "$PAGE_DIR/data/$name" "$AUX_DIR/data/$name"; do
        [[ -n "$p" && -s "$p" ]] && { echo "$p"; return 0; }
    done
    [[ -z "$url" ]] && return 1
    log "download $name" >&2
    curl -L --fail --retry 5 --retry-delay 10 -sS -o "$DATA/$name.part" "$url" \
        || { rm -f "$DATA/$name.part"; warn "download failed: $url"; return 1; }
    mv "$DATA/$name.part" "$DATA/$name"
    echo "$DATA/$name"
}

prep_one () {
    local g="$1" out="$WORK/$1"
    have "$out/edges.csv" "$out/nodes.csv" && { log "have work/$g"; return 0; }
    case "$g" in
        primekg)
            local kg mondo hpo
            kg=$(input kg.csv "$PRIMEKG_URL" "$KG_CSV") || { warn "no kg.csv; skipping primekg"; return 1; }
            mondo=$(input mondo.obo "$MONDO_URL" "$MONDO_OBO") || return 1
            hpo=$(input hp.obo "$HPO_URL") || return 1
            local chebi; chebi=$(input chebi_slim.obo "$CHEBI_URL") || { warn "no ChEBI file; drug classes left out"; chebi=""; }
            "$PY" "$SCR/prep_graphs.py" primekg --kg "$kg" --mondo "$mondo" --hpo "$hpo" --chebi "$chebi" --out "$out" ;;
        hetionet)
            local e n d u m
            e=$(input hetionet-v1.0-edges.sif.gz "$HETIO_EDGES_URL") || return 1
            n=$(input hetionet-v1.0-nodes.tsv "$HETIO_NODES_URL") || return 1
            d=$(input doid.obo "$DOID_URL") || return 1
            u=$(input uberon-basic.obo "$UBERON_URL") || return 1
            m=$(input tree-numbers.tsv "$MESH_TREES_URL") || return 1
            "$PY" "$SCR/prep_graphs.py" hetionet --edges "$e" --nodes "$n" --doid "$d" --uberon "$u" \
                --mesh-trees "$m" --out "$out" ;;
        globi)
            local e t
            e=$(input globi_edges.csv "" "$GLOBI_EDGES" "$PAGE_DIR/globi/work/globi_edges.csv" "$PAGE_DIR/derived_data/globi/globi_edges.csv") \
                || { warn "no globi_edges.csv. In VAGUE-Page run: bash globi.sh download && bash globi.sh prepare, or set GLOBI_EDGES and GLOBI_TAXONOMY in config.sh. Skipping globi."; return 1; }
            t=$(input globi_child_parent.csv "" "$GLOBI_TAXONOMY" "$PAGE_DIR/globi/work/globi_child_parent.csv" "$PAGE_DIR/derived_data/globi/globi_child_parent.csv") \
                || { warn "no globi_child_parent.csv; skipping globi"; return 1; }
            "$PY" "$SCR/prep_graphs.py" globi --edges "$e" --taxonomy "$t" --out "$out" ;;
        wikidata)
            if [[ "$MODE" != "local" ]]; then log "wikidata is sampled inside its own job"; return 0; fi
            "$PY" "$SCR/prep_wikidata.py" --out "$out" --cache "$ARA_ROOT/cache/sparql" --chains "$WD_CHAINS" \
                --bridges "$WD_BRIDGES" --contact "$CONTACT" --seed "$SEED" ;;
        fixture) : ;;
        *) die "unknown graph $g" ;;
    esac
}

# Copy the pages and name sets VAGUE-Page and auxiliary already fetched, so nothing is downloaded twice.
seed_caches () {
    [[ "$SMOKE" == "1" ]] && return 0
    local d n=0 mark="$ARA_ROOT/cache/.seeded"
    touch "$mark"
    for d in $CACHE_FROM; do
        [[ -d "$d/wiki_cache" || -d "$d/gbif_cache" ]] || continue
        n=$((n + 1))
        grep -qxF "$d" "$mark" && continue          # copied on an earlier run
        [[ -d "$d/wiki_cache" ]] && { log "reuse $d/wiki_cache"; cp -rn "$d/wiki_cache/." "$WIKI/"; }
        [[ -d "$d/gbif_cache" ]] && { log "reuse $d/gbif_cache"; cp -rn "$d/gbif_cache/." "$NAMES/"; }
        echo "$d" >> "$mark"
    done
    [[ $n -eq 0 ]] && warn "no earlier page caches found in: $CACHE_FROM (every page will be fetched; set CACHE_FROM in config.sh if they live elsewhere)"
    log "cache: $(find "$WIKI" -type f | wc -l) pages, $(find "$NAMES" -type f | wc -l) name sets"
}

step_prepare () {
    if [[ "$SMOKE" == "1" ]]; then
        have "$WORK/fixture/edges.csv" || "$PY" "$ROOT/tests/make_fixture.py" --root "$ARA_ROOT" || die "fixture failed"
        # the three preparation paths, on tiny inputs
        "$PY" "$SCR/prep_graphs.py" primekg --kg "$ARA_ROOT/raw/kg.csv" --mondo "$ARA_ROOT/raw/mondo.obo" \
            --hpo "$ARA_ROOT/raw/hp.obo" --out "$ARA_ROOT/raw/work_primekg" > "$LOGS/prep_primekg.txt" || die "primekg prep failed"
        "$PY" "$SCR/prep_graphs.py" globi --edges "$ARA_ROOT/raw/globi_edges.csv" \
            --taxonomy "$ARA_ROOT/raw/globi_child_parent.csv" --out "$ARA_ROOT/raw/work_globi" > "$LOGS/prep_globi.txt" || die "globi prep failed"
        return 0
    fi
    local g
    for g in $GRAPHS_TO_RUN; do
        prep_one "$g" 2>&1 | tee "$LOGS/prep_$g.txt"
    done
    seed_caches
}

ready () { local g; for g in $GRAPHS_TO_RUN; do { have "$WORK/$g/edges.csv" || [[ "$g" == wikidata ]]; } && echo "$g"; done; }

step_graph () {
    local g
    for g in $(ready); do
        have "$WORK/$g/edges.csv" || continue
        "$PY" "$SCR/chain_census.py" --graph "$g" --work "$WORK/$g" --out "$RES/$g" --stage graph --seed "$SEED" \
            ${CENSUS_PAIRS:+--pairs "$CENSUS_PAIRS"} || warn "graph census failed for $g"
    done
}

text_one () {
    local g="$1" extra=()
    if [[ "$SMOKE" == "1" ]]; then
        extra=(--offline --bridges 40 --in-per-bridge 6 --out-per-bridge 6 --target 20)
    else
        curl -s -o /dev/null --max-time 20 "https://en.wikipedia.org/w/api.php?action=query&meta=siteinfo&format=json" \
            || die "this node cannot reach Wikipedia. Run the text stage where it can:  bash run_census.sh --local text"
        extra=(--bridges "$BRIDGES" --in-per-bridge "$IN_PER_BRIDGE" --out-per-bridge "$OUT_PER_BRIDGE"
               --target "$TARGET" --contact "$CONTACT")
        [[ -n "$CENSUS_PAIRS" ]] && extra+=(--pairs "$CENSUS_PAIRS")
    fi
    if [[ "$g" == wikidata ]] && ! have "$WORK/$g/edges.csv"; then
        curl -s -o /dev/null --max-time 30 "https://query.wikidata.org/sparql?query=ASK%7B%7D" \
            || die "this node cannot reach the Wikidata query service. Run where it can:  bash run_census.sh --local text"
        prep_one wikidata 2>&1 | tee "$LOGS/prep_wikidata.txt"
        have "$WORK/$g/edges.csv" || die "Wikidata sampling wrote nothing; see $LOGS/prep_wikidata.txt"
        "$PY" "$SCR/chain_census.py" --graph "$g" --work "$WORK/$g" --out "$RES/$g" --stage graph --seed "$SEED"
    fi
    "$PY" "$SCR/chain_census.py" --graph "$g" --work "$WORK/$g" --out "$RES/$g" --stage text --seed "$SEED" \
        --wiki-cache "$WIKI" --names-cache "$NAMES" "${extra[@]}" 2> "$LOGS/text_$g.err"
}

step_text () {
    local g ids=() id
    for g in $(ready); do
        if [[ "${FORCE:-0}" != "1" && "$SMOKE" != "1" ]] && have "$RES/$g/census.txt"; then
            log "have the text census for $g (FORCE=1 reruns it)"
            continue
        fi
        if [[ "$MODE" == "local" ]]; then
            log "text stage: $g"
            text_one "$g" || warn "text stage failed for $g (see $LOGS/text_$g.err)"
        else
            id=$(sbatch --parsable --account="$ACCOUNT" --partition="$PARTITION" --cpus-per-task=2 --mem="$CENSUS_MEM" \
                --time="$([[ "$g" == wikidata ]] && echo "$TIME_WIKIDATA" || echo "$TIME_TEXT")" --job-name="census_$g" --output="$LOGS/census_${g}_%j.out" --chdir="$ROOT" \
                --wrap="bash $ROOT/run_census.sh --local --one $g") || die "sbatch failed for $g"
            log "submitted census_$g: job $id"
            ids+=("$id")
        fi
    done
    if [[ "$MODE" != "local" && ${#ids[@]} -gt 0 ]]; then
        local dep; dep="$(IFS=:; echo "${ids[*]}")"
        id=$(sbatch --parsable --account="$ACCOUNT" --partition="$PARTITION" --time=00:10:00 --job-name=census_report \
            --dependency="afterany:$dep" --output="$LOGS/census_report_%j.out" --chdir="$ROOT" \
            --wrap="bash $ROOT/run_census.sh --local report") || die "sbatch failed for the report"
        log "submitted census_report: job $id (runs after the text jobs)"
        log "watch with: squeue -u \$USER      result: $RES/census_report.txt"
    elif [[ "$MODE" != "local" ]]; then
        step_report
    fi
}

step_report () {
    local g out="$RES/census_report.txt"
    {
        echo "# Chain census report, $(date '+%Y-%m-%d %H:%M')"
        echo "# results folder $RES; seed $SEED; the sample sizes of each graph are in its own section"
        for g in $(printf '%s\n' primekg globi wikidata hetionet $GRAPHS_TO_RUN | awk '!seen[$0]++'); do
            [[ -d "$RES/$g" || " $GRAPHS_TO_RUN " == *" $g "* ]] || continue
            echo; echo "################################################################ $g"
            [[ -s "$LOGS/prep_$g.txt" ]] && { echo "--- preparation"; cat "$LOGS/prep_$g.txt"; }
            if [[ -s "$RES/$g/census.txt" ]]; then
                [[ -s "$RES/$g/census_graph.txt" ]] && sed -n '2,$p' "$RES/$g/census_graph.txt"
                sed -n '2,$p' "$RES/$g/census.txt"
            elif [[ -s "$RES/$g/census_graph.txt" ]]; then
                cat "$RES/$g/census_graph.txt"; echo "(text stage not finished)"
            else
                echo "(nothing yet)"
            fi
        done
    } > "$out"
    log "wrote $out"
}

step_status () {
    local g
    for g in $GRAPHS_TO_RUN; do
        printf '  %-10s prepared: %-4s graph census: %-4s text census: %s\n' "$g" \
            "$(have "$WORK/$g/edges.csv" && echo yes || echo no)" \
            "$(have "$RES/$g/census_graph.txt" && echo yes || echo no)" \
            "$(have "$RES/$g/census.txt" && echo yes || echo no)"
    done
    echo "  pages cached: $(find "$WIKI" -type f | wc -l)   name sets cached: $(find "$NAMES" -type f | wc -l)"
    have "$RES/census_report.txt" && echo "  report: $RES/census_report.txt"
}

step_smoke_check () {
    "$PY" "$ROOT/tests/check_fixture.py" --root "$ARA_ROOT" || die "fixture check failed"
    # the fetching code, against a stand-in for Wikipedia with empty caches: states must match the offline run
    rm -rf "$ARA_ROOT/online"
    "$PY" "$SCR/chain_census.py" --graph fixture --work "$WORK/fixture" --out "$ARA_ROOT/online/results" --stage text \
        --wiki-cache "$ARA_ROOT/online/wiki" --names-cache "$ARA_ROOT/online/names" --fake-wiki "$ARA_ROOT" \
        --bridges 40 --in-per-bridge 6 --out-per-bridge 6 --target 20 > /dev/null 2>&1 || die "fetch path failed"
    "$PY" - "$RES/fixture/census_edges.csv" "$ARA_ROOT/online/results/census_edges.csv" <<'PYCHK' || die "fetch path gives different states"
import csv, sys
a, b = ({(r["hop"], r["source"], r["target"]): r["state"] for r in csv.DictReader(open(p))} for p in sys.argv[1:3])
assert a and a == b, f"{len(a)} offline edges, {len(b)} fetched, {sum(a.get(k) != v for k, v in b.items())} differ"
print(f"fetch path check passed: {len(a)} edges, the same states with and without fetching")
PYCHK
    for g in primekg globi; do have "$ARA_ROOT/raw/work_$g/edges.csv" || die "prep $g wrote nothing"; done
    # Wikidata sampling against a made-up Wikidata; needs rdflib, so it is skipped where rdflib is absent
    if "$PY" -c "import rdflib" 2>/dev/null; then
        rm -rf "$ARA_ROOT/wd"
        "$PY" "$ROOT/tests/make_wikidata_fixture.py" --root "$ARA_ROOT/wd" > /dev/null || die "wikidata fixture failed"
        ARA_FAKE_SPARQL="$ARA_ROOT/wd/wikidata.nt" "$PY" "$SCR/prep_wikidata.py" --out "$ARA_ROOT/wd/work" \
            --cache "$ARA_ROOT/wd/sparql" --chains film2 --bridges 50 > /dev/null || die "wikidata sampling failed"
        "$PY" "$SCR/chain_census.py" --graph wikidata --work "$ARA_ROOT/wd/work" --out "$ARA_ROOT/wd/res" --offline \
            --wiki-cache "$ARA_ROOT/wd/cache/wiki" --names-cache "$ARA_ROOT/wd/cache/names" --bridges 50 --target 5 \
            | grep -q "By topic" || die "census on the wikidata fixture failed"
        echo "wikidata sampling check passed"
    else
        echo "wikidata sampling check skipped (pip install rdflib to run it)"
    fi
    echo "SMOKE TEST PASSED"
}

if [[ -n "$ONE" ]]; then text_one "$ONE"; exit $?; fi
case "$CMD" in
    prepare) step_prepare ;;
    graph)   step_graph ;;
    text)    step_text ;;
    report)  step_report ;;
    status)  step_status ;;
    all)     step_prepare; step_graph; step_text
             if [[ "$MODE" == "local" ]]; then step_report; [[ "$SMOKE" == "1" ]] && step_smoke_check; fi ;;
    *) die "unknown command: $CMD (see bash run_census.sh --help)" ;;
esac
