#!/bin/bash
# Larger open models: three 70B-class models on the evaluation set, same prompts, conditions and scoring as the nine
# open models (pilot_local.py: the option letter with the highest next-token probability). Answers go to
# eval4/answers_big/, apart from the nine models' eval4/answers/, so the paper's nine-model numbers do not change.
#
#   bash run_big.sh check      access to each model (gated ones need an accepted license), the Hugging Face cache, free space
#   bash run_big.sh download   downloads the weights on a CPU node (about 140 to 160 GB per model, 450 GB for all three), so GPU hours are not spent on it
#   bash run_big.sh run        one GPU job per model, BIG_GPUS GPUs each; every condition of every question; resumes
#   bash run_big.sh status     answers on disk per model, against the number expected
#   bash run_big.sh judge      the open-ended judge (JUDGE_MODEL) on these models' answers, as for the nine models
#   bash run_big.sh report     these models beside the nine open models (eval4/answers_big/big_report.txt), and the
#                              paper's full report on them (eval4/answers_big/report_full_big.txt)
#
# Settings: BIG_MODELS (default "meta-llama/Llama-3.3-70B-Instruct Qwen/Qwen2.5-72B-Instruct OpenGVLab/InternVL3-78B-hf"),
# BIG_GPUS (4: bf16 weights of 140 to 160 GB need more than two 80 GB GPUs), BIG_TIME (24:00:00), BIG_BATCH (4), BIG_MEM (300G), BIG_HF_HOME (where the weights are kept; default: your HF_HOME).
# Order: check, download, run, judge, report.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$ROOT/config.sh"
[[ -n "$PY_MODULE" ]] && command -v module >/dev/null 2>&1 && module load "$PY_MODULE"
EV="$ARA_ROOT/eval4"; LOGS="$ARA_ROOT/logs"; OUT="$EV/answers_big"; JUD="$EV/judged_big"; SCR="$ROOT/scripts"
mkdir -p "$LOGS" "$OUT"
MODELS="${BIG_MODELS:-meta-llama/Llama-3.3-70B-Instruct Qwen/Qwen2.5-72B-Instruct OpenGVLab/InternVL3-78B-hf}"
NG="${BIG_GPUS:-4}"; TIME="${BIG_TIME:-24:00:00}"; BATCH="${BIG_BATCH:-4}"; MEM="${BIG_MEM:-300G}"
HFH=""; [[ -n "${BIG_HF_HOME:-}" ]] && HFH="export HF_HOME=$BIG_HF_HOME; "
log () { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }
die () { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }
ls "$EV"/items_*.jsonl >/dev/null 2>&1 || die "no items in $EV"
need_sbatch () { command -v sbatch >/dev/null 2>&1 || die "sbatch not found"; }

case "${1:-}" in
    check)
        [[ -n "${BIG_HF_HOME:-}" ]] && export HF_HOME="$BIG_HF_HOME"
        $PY - $MODELS <<'PYEOF'
import os, shutil, sys
try:
    from huggingface_hub import HfApi, scan_cache_dir
    from huggingface_hub.constants import HF_HUB_CACHE
except ImportError:
    sys.exit("huggingface_hub is not installed in this Python; load the environment the open models ran in")
api = HfApi()
print(f"Hugging Face cache: {HF_HUB_CACHE}")
os.makedirs(HF_HUB_CACHE, exist_ok=True)
print(f"free space there: {shutil.disk_usage(HF_HUB_CACHE).free / 1e9:,.0f} GB (each model needs 140 to 160 GB)")
try:
    import transformers
    v = tuple(int(x) for x in transformers.__version__.split(".")[:2])
    print(f"transformers {transformers.__version__}" + ("" if v >= (4, 52) else "  TOO OLD for InternVL3-78B-hf: needs 4.52 or newer (pip install -U transformers)"))
except ImportError:
    print("transformers is not installed in this Python")
cached = {}
try:
    cached = {r.repo_id: r.size_on_disk for r in scan_cache_dir(HF_HUB_CACHE).repos}
except Exception:
    pass
for m in sys.argv[1:]:
    try:
        info = api.model_info(m, files_metadata=True)
        size = sum((s.size or 0) for s in info.siblings if s.rfilename.endswith(".safetensors")) / 1e9
        print(f"  {m}: access ok, {size:,.0f} GB of weights; in cache: {cached.get(m, 0) / 1e9:,.0f} GB")
    except Exception as e:
        msg = str(e).splitlines()[0][:160]
        print(f"  {m}: NO ACCESS ({msg}). For a gated model, accept its license on huggingface.co while logged in, "
              f"and make sure a token is saved (huggingface-cli login).")
PYEOF
        ;;
    download)
        need_sbatch
        for m in $MODELS; do
            cmd="${HFH}$PY -c \"from huggingface_hub import snapshot_download as s; print(s('$m', allow_patterns=['*.json','*.safetensors','tokenizer*','*.model','*.txt','*.jinja']))\" && echo DOWNLOAD DONE"
            id=$(sbatch --parsable --account="$ACCOUNT" --partition="$PARTITION" --cpus-per-task=4 --mem=16G --time=08:00:00 \
                --job-name="dl_${m##*/}" --output="$LOGS/big_download_%x_%j.out" --chdir="$ROOT" --wrap="$cmd") || die "sbatch failed for $m"
            log "downloading $m: job $id (log ends with DOWNLOAD DONE)"
        done ;;
    run)
        need_sbatch
        for m in $MODELS; do
            cmd="${HFH}export HF_HUB_OFFLINE=1; $PY $SCR/pilot_local.py --items '$EV/items_*.jsonl' --model $m --out $OUT --batch $BATCH"
            id=$(sbatch --parsable --account="$ACCOUNT" --partition="$GPU_PARTITION" --gpus-per-node="$NG" --cpus-per-task=8 \
                --mem="$MEM" --time="$TIME" --job-name="big_${m##*/}" --output="$LOGS/big_model_%x_%j.out" --chdir="$ROOT" \
                --wrap="$cmd") || die "sbatch failed for $m"
            log "submitted $m on $NG GPUs: job $id. If it reaches the time limit, run this step again; it resumes."
        done ;;
    status)
        $PY - "$EV" "$OUT" $MODELS <<'PYEOF'
import glob, json, os, re, sys
sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
ev, out, models = sys.argv[1], sys.argv[2], sys.argv[3:]
from pilot_eval import conditions_for
items = [json.loads(l) for p in sorted(glob.glob(os.path.join(ev, "items_*.jsonl"))) for l in open(p, encoding="utf-8")]
want = sum(len(conditions_for(it)) for it in items)
for m in models:
    p = os.path.join(out, re.sub(r"[^A-Za-z0-9._-]", "_", m.rstrip("/").split("/")[-1]) + ".jsonl")
    n = sum(1 for _ in open(p, encoding="utf-8")) if os.path.exists(p) else 0
    print(f"  {m:<45}{n:>9,} of {want:,} answers")
PYEOF
        command -v squeue >/dev/null 2>&1 && squeue -u "$USER" -o "%.10i %.28j %.3t %.11M %.11l" | grep -E "JOBID|big_|dl_" ;;
    judge)
        need_sbatch
        ls "$OUT"/*.jsonl >/dev/null 2>&1 || die "no answers yet"
        ng=1; [[ "$JUDGE_MODEL" =~ (24B|27b|32B|30B) ]] && ng=${EXT_BIG_GPUS:-2}
        id=$(sbatch --parsable --account="$ACCOUNT" --partition="$GPU_PARTITION" --gpus-per-node=$ng --cpus-per-task=4 \
            --mem=96G --time="${JUDGE_TIME:-08:00:00}" --job-name=big_judge --output="$LOGS/big_judge_%j.out" --chdir="$ROOT" \
            --wrap="$PY $SCR/pilot_judge.py --items $EV/items_*.jsonl --answers $OUT --model $JUDGE_MODEL --out $JUD") \
            || die "sbatch failed for the judge"
        log "submitted the judge ($JUDGE_MODEL): job $id. When it finishes: bash run_big.sh report" ;;
    report)
        ls "$OUT"/*.jsonl >/dev/null 2>&1 || die "no answers yet"
        $PY "$SCR/api_report.py" --items $EV/items_*.jsonl --answers "$OUT" --open-answers "$EV/answers" --out "$OUT/big_report.txt"
        J=""; ls "$JUD"/*.jsonl >/dev/null 2>&1 && J="--judged $JUD"
        $PY "$SCR/pilot_eval.py" report --items $EV/items_*.jsonl --answers "$OUT" $J --out "$OUT/report_full_big.txt" > /dev/null \
            && log "full report: $OUT/report_full_big.txt" ;;
    *) sed -n '2,16p' "$0" ;;
esac
