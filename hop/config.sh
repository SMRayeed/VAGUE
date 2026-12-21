# Settings for the entry points in this folder. Inputs, caches and results are written under $ARA_ROOT.
# Settings for run_census.sh, run_pilot.sh and run_full.sh. Every value can also be set in the environment,
# e.g.  PAGE_DIR=~/VAGUE/page GRAPHS_TO_RUN="hetionet" bash run_census.sh all

# ---------------------------------------------------------------- where things are
PAGE_DIR="${PAGE_DIR:-$VAGUE_ROOT/page}"        # the page experiments (derived_data/, data/, work/, globi/)
AUX_DIR="${AUX_DIR:-$HOME/aux_data}"        # an optional second folder of inputs (data/, work/)
# Folders that may hold pages and name sets fetched earlier (a wiki_cache and a gbif_cache inside each). Those
# that exist are copied into this project's cache once, so nothing is downloaded twice.
CACHE_FROM="${CACHE_FROM:-$PAGE_DIR/work $PAGE_DIR/globi/work $AUX_DIR/work}"
if [[ -z "${ARA_ROOT:-}" ]]; then            # inputs, caches and results of this project
    if [[ -d ${VAGUE_SCRATCH} ]]; then ARA_ROOT=${VAGUE_SCRATCH}/ara_ext; else ARA_ROOT="$PWD/run_ext"; fi
fi

# Inputs are looked for in $ARA_ROOT/data, then in the VAGUE-Page and auxiliary checkouts, and downloaded only when
# they are in none of them. To point at a file directly, set its variable:
KG_CSV="${KG_CSV:-}"                         # PrimeKG kg.csv
MONDO_OBO="${MONDO_OBO:-}"
GLOBI_EDGES="${GLOBI_EDGES:-}"               # VAGUE-Page's globi_edges.csv
GLOBI_TAXONOMY="${GLOBI_TAXONOMY:-}"         # VAGUE-Page's globi_child_parent.csv

# ---------------------------------------------------------------- what to run
GRAPHS_TO_RUN="${GRAPHS_TO_RUN:-primekg globi wikidata}"   # hetionet failed the first gate; add it back here to rerun it
WD_CHAINS="${WD_CHAINS:-}"                   # Wikidata chain ids to sample, comma separated; empty means all
WD_BRIDGES="${WD_BRIDGES:-500}"              # bridges sampled per Wikidata chain
BRIDGES="${BRIDGES:-400}"                    # bridges with a page, per relation pair
IN_PER_BRIDGE="${IN_PER_BRIDGE:-5}"          # edges A -> B measured per bridge (one page fetch each)
OUT_PER_BRIDGE="${OUT_PER_BRIDGE:-12}"       # edges B -> C measured per bridge (all on B's page)
TARGET="${TARGET:-200}"                      # buildable chains wanted in each cell
SEED="${SEED:-0}"
RES_NAME="${RES_NAME:-results}"              # census results folder under $ARA_ROOT; the full build uses results_full
CENSUS_PAIRS="${CENSUS_PAIRS:-}"             # relation pairs for the census, e.g. "feedsOn>feedsOn"; empty means all
CENSUS_MEM="${CENSUS_MEM:-8G}"               # memory of a census job

# ---------------------------------------------------------------- the full build (run_full.sh)
# Census size per domain: bridges with a page, edges in and out per bridge. Wikidata reuses the sample on disk.
FULL_PRIMEKG="${FULL_PRIMEKG:-6000 20 30}"   # more bridges than PrimeKG has, so every bridge is read
FULL_GLOBI="${FULL_GLOBI:-4000 6 20}"
FULL_WIKIDATA="${FULL_WIKIDATA:-500 8 30}"
FULL_PER_KEY="${FULL_PER_KEY:-200}"          # items per cell without a silent hop, per domain
FULL_PER_SILENT="${FULL_PER_SILENT:-80}"     # items per cell with a silent hop, per domain
FULL_HOP1_PER_STATE="${FULL_HOP1_PER_STATE:-100}"   # first-hop items per state, per domain
FULL_TIME_CENSUS="${FULL_TIME_CENSUS:-24:00:00}"
FULL_TIME_BUILD="${FULL_TIME_BUILD:-24:00:00}"
FULL_TIME_MODEL="${FULL_TIME_MODEL:-16:00:00}"
JUDGE_MODEL="${JUDGE_MODEL:-Qwen/Qwen3-VL-32B-Instruct}"   # open model that re-checks open-ended answers
DENSE_MODEL="${DENSE_MODEL:-BAAI/bge-base-en-v1.5}"         # encoder of the dense and two-step retrievers
REASON_MODELS="${REASON_MODELS:-Qwen/Qwen3-8B Qwen/Qwen3-32B}"   # reasoning models, each asked with and without thinking
REASON_ENGINE="${REASON_ENGINE:-hf}"           # hf, or vllm when vLLM is installed (several times faster)
REASON_TIME="${REASON_TIME:-24:00:00}"
REASON_MAX_THINK="${REASON_MAX_THINK:-4096}"   # new tokens of thinking before the answer is forced

# ---------------------------------------------------------------- the pilot (run_pilot.sh)
PILOT_MODELS="${PILOT_MODELS-gpt-6.2-sol gpt-6-luna}"      # model names for the chat API; set to "" to ask none
# open models run on a GPU node (run_pilot.sh local): five text models and three vision-language models
# Five open families. Qwen 0.5B, OLMo and Granite are left out: they score under 50% even when the bridge is named.
LOCAL_MODELS="${LOCAL_MODELS:-Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-14B-Instruct Qwen/Qwen3-VL-8B-Instruct Qwen/Qwen3-VL-32B-Instruct google/gemma-3-12b-it google/gemma-3-27b-it OpenGVLab/InternVL3_5-8B-HF mistralai/Mistral-Small-3.1-24B-Instruct-2503 meta-llama/Llama-3.2-11B-Vision-Instruct}"
GPU_PARTITION="${GPU_PARTITION:-gpu}"
PILOT_REASONING="${PILOT_REASONING:-low}"                  # reasoning_effort sent with each question; empty sends none
PILOT_BASE_URL="${PILOT_BASE_URL:-https://api.openai.com/v1}"
PILOT_KEYS="${PILOT_KEYS:-$HOME/.vague_keys}"             # file that exports OPENAI_API_KEY; never inside the repo
PILOT_PER_KEY="${PILOT_PER_KEY:-15}"                       # items per cell without a silent hop, per domain
PILOT_PER_SILENT="${PILOT_PER_SILENT:-8}"                  # items per cell with a silent hop, per domain
HOP1_PER_STATE="${HOP1_PER_STATE:-25}"                     # first-hop items per state, per domain
HOP1_TRIES="${HOP1_TRIES:-250}"                            # chains examined per state for first-hop items
LOCAL_TIME="${LOCAL_TIME:-02:00:00}"                       # time limit of one open-model job
MAIN_POOL="${MAIN_POOL:-1}"                                # 1 keeps the pilot's passage pool on main items; the full build drops it

# ---------------------------------------------------------------- web access
# Wikipedia asks scripts to identify themselves. Anything you put here is sent to Wikipedia in the User-Agent
# header; leave it empty to send only the script's name.
CONTACT="${CONTACT:-}"

# ---------------------------------------------------------------- SLURM and Python
ACCOUNT="${ACCOUNT:-${ACCOUNT}}"
PARTITION="${PARTITION:-cpu}"
TIME_TEXT="${TIME_TEXT:-04:00:00}"
TIME_WIKIDATA="${TIME_WIKIDATA:-16:00:00}"    # sampling Wikidata and reading its pages, in one job
PY="${PY:-python3}"                          # standard library only; Python 3.9 or newer
PY_MODULE="${PY_MODULE:-}"                   # e.g. python/3.12, loaded first when set

# ---------------------------------------------------------------- download links (used only when a file is missing)
PRIMEKG_URL="${PRIMEKG_URL:-https://dataverse.harvard.edu/api/access/datafile/6180620}"
MONDO_URL="${MONDO_URL:-https://github.com/monarch-initiative/mondo/releases/latest/download/mondo.obo}"
CHEBI_URL="${CHEBI_URL:-https://raw.githubusercontent.com/obophenotype/chebi_obo_slim/main/chebi_slim.obo}"
HPO_URL="${HPO_URL:-https://raw.githubusercontent.com/obophenotype/human-phenotype-ontology/master/hp.obo}"
DOID_URL="${DOID_URL:-https://raw.githubusercontent.com/DiseaseOntology/HumanDiseaseOntology/main/src/ontology/doid.obo}"
UBERON_URL="${UBERON_URL:-https://github.com/obophenotype/uberon/releases/latest/download/uberon-basic.obo}"
MESH_TREES_URL="${MESH_TREES_URL:-https://raw.githubusercontent.com/dhimmel/mesh/gh-pages/data/tree-numbers.tsv}"
HETIO_EDGES_URL="${HETIO_EDGES_URL:-https://media.githubusercontent.com/media/hetio/hetionet/main/hetnet/tsv/hetionet-v1.0-edges.sif.gz}"
HETIO_NODES_URL="${HETIO_NODES_URL:-https://raw.githubusercontent.com/hetio/hetionet/main/hetnet/tsv/hetionet-v1.0-nodes.tsv}"

# ---------------------------------------------------------------- the extension pilot (run_ext.sh)
MAIN_ROOT="${MAIN_ROOT:-${VAGUE_SCRATCH}/ara}"      # the main project: read only (kg.csv, page caches)
EXT_DOMAINS="${EXT_DOMAINS:-cyber genepath corporate scholar chem}"
EXT_SHARED_CACHE="${EXT_SHARED_CACHE:-1}"    # 1: use the main project's page and SPARQL caches (pages are only added)
EXT_WD_BRIDGES="${EXT_WD_BRIDGES:-200}"      # bridges sampled per Wikidata-based chain
EXT_CENSUS="${EXT_CENSUS:-300 5 12}"         # census: bridges with a page per pair, edges in and out per bridge
EXT_PER_KEY="${EXT_PER_KEY:-30}"             # pilot items per cell without a silent hop, per domain
EXT_PER_SILENT="${EXT_PER_SILENT:-10}"
EXT_HOP1_PER_STATE="${EXT_HOP1_PER_STATE:-25}"
EXT_TIME_PREP="${EXT_TIME_PREP:-12:00:00}"
EXT_TIME_MODEL="${EXT_TIME_MODEL:-04:00:00}"

# ---------------------------------------------------------------- gene pathways full build for Eval (run_gene.sh)
# Census size: bridges (proteins) with a page, edges in (drugs) and out (pathways, processes) per bridge. Larger
# than PrimeKG's target proteins with a page, so every such protein is read. Items use the FULL_* caps above.
GENE_CENSUS="${GENE_CENSUS:-4000 10 30}"
ATTACK_URL="${ATTACK_URL:-https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/enterprise-attack/enterprise-attack.json}"
REACTOME_NAMES_URL="${REACTOME_NAMES_URL:-https://reactome.org/download/current/ReactomePathways.txt}"
REACTOME_REL_URL="${REACTOME_REL_URL:-https://reactome.org/download/current/ReactomePathwaysRelation.txt}"
GO_URL="${GO_URL:-http://purl.obolibrary.org/obo/go/go-basic.obo}"
HGNC_URL="${HGNC_URL:-https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt}"

# ---------------------------------------------------------------- VAGUE-Large (run_large.sh)
# Census depth: bridges, edges in and edges out per bridge. Deeper than the main build's full census (PrimeKG 6000 20 30,
# GloBI 4000 6 20, Wikidata 500 8 30), so the category-level cells find chains Eval did not use.
LARGE_PRIMEKG="${LARGE_PRIMEKG:-6000 60 100}"
LARGE_GLOBI="${LARGE_GLOBI:-12000 20 60}"
LARGE_WIKIDATA="${LARGE_WIKIDATA:-2000 20 60}"    # Wikidata: bridges sampled per chain type, and the census depth
LARGE_WD_POOL="${LARGE_WD_POOL:-150000}"          # edges of each chain's anchor property to draw bridges from
# Caps per domain: cells without an absent hop, cells with one, first-hop items per state; items per bridge in a cell.
LARGE_PER_KEY="${LARGE_PER_KEY:-1000}"
LARGE_PER_SILENT="${LARGE_PER_SILENT:-400}"
LARGE_HOP1_PER_STATE="${LARGE_HOP1_PER_STATE:-400}"
LARGE_PER_BRIDGE="${LARGE_PER_BRIDGE:-3}"
# Overlap with Eval: "chain" leaves out Eval's exact chains and marks items that share an Eval bridge
# (shares_eval_bridge); "bridge" leaves out every Eval bridge (much smaller in PrimeKG and gene pathways).
LARGE_EXCLUDE="${LARGE_EXCLUDE:-chain}"
# Evaluation of Large: three models across the size range, no passage and both passages (first-hop: the four passages).
LARGE_MODELS="${LARGE_MODELS:-Qwen/Qwen2.5-7B-Instruct google/gemma-3-27b-it Qwen/Qwen3-VL-32B-Instruct}"
LARGE_CONDS="${LARGE_CONDS:-closed,p12,pool}"

# ---------------------------------------------------------------- evidence-state detection (run_detect.sh)
DETECT_MODEL="${DETECT_MODEL:-microsoft/deberta-v3-large}"     # the trained three-way detector
DETECT_FALLBACK="${DETECT_FALLBACK:-roberta-large}"            # used if the first model's tokenizer cannot be loaded
DETECT_SEEDS="${DETECT_SEEDS:-0 1 2}"
DETECT_SQUAD="${DETECT_SQUAD:-deepset/roberta-large-squad2}"   # extractive reader trained on SQuAD 2.0 (has a no-answer score)
DETECT_LLMS="${DETECT_LLMS:-Qwen/Qwen2.5-14B-Instruct Qwen/Qwen3-VL-32B-Instruct}"   # LLM judges, no training
DETECT_TIME="${DETECT_TIME:-02:00:00}"
# More trained detectors, as tag=model. DeBERTa-v3 needs `pip install sentencepiece protobuf`; ModernBERT needs
# transformers 4.48 or later. The reranker is a cross-encoder trained for passage relevance.
DETECT_MORE="${DETECT_MORE:-deberta=microsoft/deberta-v3-large modernbert=answerdotai/ModernBERT-large reranker=BAAI/bge-reranker-large}"
DETECT_MORE_SETTINGS="${DETECT_MORE_SETTINGS:-disjoint wikidata}"
DETECT_LORA="${DETECT_LORA:-Qwen/Qwen2.5-7B-Instruct}"       # LLM fine-tuned with LoRA for the three-way task
DETECT_LORA_TAG="${DETECT_LORA_TAG:-qwen7b-lora}"
