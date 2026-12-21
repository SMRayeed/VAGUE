#!/bin/bash
# Evidence-state detection: do existing sufficiency detectors catch category-level evidence, and can a detector
# trained on VAGUE-Large recover the three states on VAGUE-Eval? Written under $ARA_ROOT/detect.
#
#   bash run_detect.sh data        hop-level examples from Eval (eval4/) and Large (large/final/); seconds, no job
#   bash run_detect.sh train       the three-way detector: 3 training settings x seeds (one GPU job each, about 20 minutes)
#   bash run_detect.sh train-more  the same detector with other encoders (DETECT_MORE in config.sh), bridge-disjoint training
#   bash run_detect.sh lora        an LLM fine-tuned for the three-way task with LoRA (needs: pip install peft)
#   bash run_detect.sh baselines   detectors without training on VAGUE: a SQuAD 2.0 reader and LLM judges (GPU jobs)
#   bash run_detect.sh fair        the same existing detectors on one hop asked on its own: a single-hop question that names
#                                  the hop's source entity, the candidates and one passage (GPU jobs). Run `data` again first.
#   bash run_detect.sh report      detect/detect_report.txt, and detect/gate_report.txt: detect, then decline (no GPU)
#   bash run_detect.sh status      which prediction files exist, and the jobs
#
# train and baselines are independent and can be submitted together. Every job resumes or skips finished work.
# For the debug partition: GPU_PARTITION=debug EXT_BIG_GPUS=1 DETECT_TIME=00:59:00 bash run_detect.sh train

set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$ROOT/config.sh"
[[ -n "$PY_MODULE" ]] && command -v module >/dev/null 2>&1 && module load "$PY_MODULE"
export ARA_ROOT
SCR="$ROOT/scripts"; LOGS="$ARA_ROOT/logs"; DET="$ARA_ROOT/detect"
log () { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }
die () { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }
mkdir -p "$DET/pred" "$LOGS"
need () { command -v sbatch >/dev/null 2>&1 || die "sbatch not found"; [[ -s "$DET/eval.jsonl" && -s "$DET/large.jsonl" ]] || die "run: bash run_detect.sh data first"; }
ngpu () { local n=1; [[ "$1" =~ (24B|27b|32B|30B) ]] && n=${EXT_BIG_GPUS:-2}; echo "$n"; }
gpu_job () {   # name, gpus, command
    sbatch --parsable --account="$ACCOUNT" --partition="$GPU_PARTITION" --gpus-per-node="$2" --cpus-per-task=4 --mem=64G \
        --time="$DETECT_TIME" --job-name="$1" --output="$LOGS/$1_%j.out" --chdir="$ROOT" --wrap="$3"
}

case "${1:-}" in
    data)
        ls "$ARA_ROOT"/eval4/items_*.jsonl >/dev/null 2>&1 || die "no Eval items in $ARA_ROOT/eval4 (bash run_gene.sh report)"
        ls "$ARA_ROOT"/large/final/items_*.jsonl >/dev/null 2>&1 || die "no Large items in $ARA_ROOT/large/final (bash run_large.sh build)"
        "$PY" "$SCR/detect_data.py" --items "$ARA_ROOT/eval4/items_*.jsonl" --out "$DET/eval.jsonl" --seed "$SEED" || die "failed"
        "$PY" "$SCR/detect_data.py" --items "$ARA_ROOT/large/final/items_*.jsonl" --out "$DET/large.jsonl" --seed "$SEED" || die "failed" ;;
    train)
        need
        for s in all disjoint wikidata; do
            for k in $DETECT_SEEDS; do
                [[ -s "$DET/pred/${s}_seed$k.jsonl" ]] && { log "$s seed $k: done"; continue; }
                id=$(gpu_job "detect_${s}_$k" 1 "$PY $SCR/detect_train.py --train $DET/large.jsonl --test $DET/eval.jsonl --setting $s \
--seed $k --model $DETECT_MODEL --fallback $DETECT_FALLBACK --out $DET/pred") || die "sbatch failed"
                log "submitted the detector, training on '$s', seed $k: job $id"
            done
        done ;;
    train-more)
        need
        for pair in $DETECT_MORE; do
            tag="${pair%%=*}"; m="${pair#*=}"
            for s in $DETECT_MORE_SETTINGS; do
                for k in $DETECT_SEEDS; do
                    [[ -s "$DET/pred/${s}_${tag}_seed$k.jsonl" ]] && { log "$tag, $s, seed $k: done"; continue; }
                    id=$(gpu_job "detect_${tag}_${s}_$k" 1 "$PY $SCR/detect_train.py --train $DET/large.jsonl --test $DET/eval.jsonl --setting $s \
--seed $k --model $m --fallback '' --tag $tag --out $DET/pred") || die "sbatch failed"
                    log "submitted $tag ($m), training on '$s', seed $k: job $id"
                done
            done
        done ;;
    lora)
        need
        for s in $DETECT_MORE_SETTINGS; do
            for k in $DETECT_SEEDS; do
                [[ -s "$DET/pred/${s}_${DETECT_LORA_TAG}_seed$k.jsonl" ]] && { log "LoRA, $s, seed $k: done"; continue; }
                id=$(gpu_job "detect_lora_${s}_$k" 1 "$PY $SCR/detect_lora.py --train $DET/large.jsonl --test $DET/eval.jsonl --setting $s \
--seed $k --model $DETECT_LORA --tag $DETECT_LORA_TAG --out $DET/pred") || die "sbatch failed"
                log "submitted the LoRA-tuned LLM ($DETECT_LORA), training on '$s', seed $k: job $id"
            done
        done ;;
    baselines)
        need
        id=$(gpu_job detect_squad2 1 "$PY $SCR/detect_baselines.py --kind squad2 --test $DET/eval.jsonl --model $DETECT_SQUAD --out $DET/pred --batch 32") \
            || die "sbatch failed"
        log "submitted the SQuAD 2.0 reader ($DETECT_SQUAD): job $id"
        for m in $DETECT_LLMS; do
            id=$(gpu_job "detect_llm_${m##*/}" "$(ngpu "$m")" "$PY $SCR/detect_baselines.py --kind llm-binary --test $DET/eval.jsonl --model $m --out $DET/pred; \
$PY $SCR/detect_baselines.py --kind llm-three --test $DET/eval.jsonl --model $m --out $DET/pred") || die "sbatch failed for $m"
            log "submitted the LLM judges with $m (sufficiency, then three-way): job $id"
        done ;;
    fair)
        need
        grep -q '"hop_question"' "$DET/eval.jsonl" || die "the examples have no single-hop question yet; run: bash run_detect.sh data"
        id=$(gpu_job detect_squad2_hop 1 "$PY $SCR/detect_baselines.py --kind squad2-hop --test $DET/eval.jsonl --model $DETECT_SQUAD --out $DET/pred --batch 32") \
            || die "sbatch failed"
        log "submitted the SQuAD 2.0 reader on single hops: job $id"
        for m in $DETECT_LLMS; do
            id=$(gpu_job "detect_hop_${m##*/}" "$(ngpu "$m")" "$PY $SCR/detect_baselines.py --kind llm-binary-hop --test $DET/eval.jsonl --model $m --out $DET/pred") \
                || die "sbatch failed for $m"
            log "submitted the LLM sufficiency judge on single hops with $m: job $id"
        done ;;
    report)
        [[ -s "$DET/eval.jsonl" ]] || die "run: bash run_detect.sh data first"
        "$PY" "$SCR/detect_report.py" --test "$DET/eval.jsonl" --pred "$DET/pred" --out "$DET/detect_report.txt" > /dev/null || die "report failed"
        "$PY" "$SCR/detect_gate.py" --items "$ARA_ROOT/eval4/items_*.jsonl" --answers "$ARA_ROOT/eval4/answers" --test "$DET/eval.jsonl" \
            --pred "$DET/pred" --out "$DET/gate_report.txt" > /dev/null || die "gate report failed"
        log "reports: $DET/detect_report.txt and $DET/gate_report.txt" ;;
    status)
        for f in "$DET"/eval.jsonl "$DET"/large.jsonl; do [[ -s "$f" ]] && printf '  %-28s %7s examples\n' "$(basename "$f")" "$(wc -l < "$f")"; done
        for f in "$DET"/pred/*.jsonl; do [[ -e "$f" ]] && printf '  %-52s %7s predictions\n' "$(basename "$f")" "$(wc -l < "$f")"; done
        command -v squeue >/dev/null 2>&1 && { echo "--- jobs"; squeue -u "$USER" -o "%.10i %.30j %.3t %.11M %.11l"; } ;;
    *) sed -n '2,13p' "$0" ;;
esac
