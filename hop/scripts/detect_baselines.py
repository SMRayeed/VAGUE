#!/usr/bin/env python3
"""Detectors that need no training on VAGUE, run on the Eval examples (GPU).

    python3 detect_baselines.py --kind squad2     --test detect/eval.jsonl --model deepset/roberta-large-squad2 --out detect/pred
    python3 detect_baselines.py --kind llm-binary --test detect/eval.jsonl --model Qwen/Qwen2.5-14B-Instruct    --out detect/pred
    python3 detect_baselines.py --kind llm-three  --test detect/eval.jsonl --model Qwen/Qwen2.5-14B-Instruct    --out detect/pred

squad2      an extractive reader trained on SQuAD 2.0, which holds unanswerable questions. Given the question and both
            passages, the context counts as sufficient when the best answer span scores above the no-answer score.
            Second-hop examples only.
llm-binary  a sufficiency judge in the style of the Sufficient Context autorater: an LLM reads the question and both
            passages and says whether they are sufficient to answer. Second-hop examples only.
squad2-hop, llm-binary-hop   the same two detectors on one hop asked on its own: a single-hop question that names
            the hop's source entity, the candidates, and that entity's passage. First-hop and second-hop examples.
llm-three   the same LLM is given the three-way task without training: does the passage name one of the candidates,
            only a category they belong to, or neither? First-hop and second-hop examples.
Writes <out>/<kind>_<model>.jsonl with one line per example.
"""
import argparse
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BINARY = ("You are checking whether a context is sufficient to answer a question.\n\n{ctx}\n\nQuestion: {q}\n\n"
          "A context is sufficient when it contains all the information needed to give one definite answer to the question. "
          "A context that is on topic but leaves the answer open is insufficient.\n"
          "Is the context sufficient to answer the question? Reply with one letter.\nA. Sufficient\nB. Insufficient")
BINARY_HOP = ("You are checking whether a passage is sufficient to answer a question.\n\nPassage:\n{p}\n\nQuestion: {q}\n"
              "Candidates: {c}\n\n"
              "A passage is sufficient when it contains the information needed to pick one candidate as the answer. "
              "A passage that is on topic but leaves the choice among the candidates open is insufficient.\n"
              "Is the passage sufficient to answer the question? Reply with one letter.\nA. Sufficient\nB. Insufficient")
THREE = ("Passage:\n{p}\n\nQuestion: {q}\n\nCandidates: {c}\n\n"
         "What does the passage say about the candidates? Reply with one letter.\n"
         "A. The passage names one of the candidates.\n"
         "B. The passage names none of the candidates, but names a category that the candidates belong to.\n"
         "C. The passage names neither a candidate nor a category of the candidates.")


def read(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def context(r):
    return f"Passage 1:\n{r['passage_1']}\n\nPassage 2:\n{r['passage_2']}"


def run_llm(rows, a, dst, done):
    from pilot_local import load
    tok, model, render, ids = load(a.model, a.dtype)
    three = a.kind == "llm-three"
    names = ["named", "family", "silent"] if three else ["sufficient", "insufficient"]
    hop = a.kind == "llm-binary-hop"
    todo = [r for r in rows if r["id"] not in done and (three or hop or r["hop"] == 2)]
    if three:
        make = lambda r: THREE.format(p=r["passage"], q=r["question"], c="; ".join(r["candidates"]))      # noqa: E731
    elif hop:
        make = lambda r: BINARY_HOP.format(p=r["passage"], q=r["hop_question"], c="; ".join(r["candidates"]))  # noqa: E731
    else:
        make = lambda r: BINARY.format(ctx=context(r), q=r["question"])                                   # noqa: E731
    todo.sort(key=lambda r: len(make(r)))
    with open(dst, "a", encoding="utf-8") as fh:
        for i in range(0, len(todo), a.batch):
            chunk = todo[i:i + a.batch]
            enc = tok([render(make(r)) for r in chunk], return_tensors="pt", padding=True, truncation=True,
                      max_length=a.max_length, add_special_tokens=False).to(model.device)
            enc.pop("token_type_ids", None)
            with torch.no_grad():
                lp = torch.log_softmax(model(**enc).logits[:, -1, :].float(), dim=-1)
            for r, row in zip(chunk, lp):
                sc = [max(row[j].item() for j in js) for js in ids][:len(names)]
                fh.write(json.dumps({"id": r["id"], "pred": names[max(range(len(sc)), key=lambda k: sc[k])],
                                     "detector": f"{a.kind}:{a.model.split('/')[-1]}"}) + "\n")
            fh.flush()
            if (i // a.batch) % 50 == 0:
                print(f"  {i + len(chunk)}/{len(todo)}", flush=True)


def run_squad2(rows, a, dst, done):
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForQuestionAnswering.from_pretrained(a.model).to(device).eval()
    hop = a.kind == "squad2-hop"
    todo = [r for r in rows if r["id"] not in done and (hop or r["hop"] == 2)]
    ask = (lambda r: r["hop_question"] + " Candidates: " + "; ".join(r["candidates"]) + ".") if hop else (lambda r: r["question"])
    ctx_of = (lambda r: r["passage"]) if hop else (lambda r: r["passage_1"] + "\n\n" + r["passage_2"])
    with open(dst, "a", encoding="utf-8") as fh:
        for i in range(0, len(todo), a.batch):
            chunk = todo[i:i + a.batch]
            enc = tok([ask(r) for r in chunk], [ctx_of(r) for r in chunk],
                      truncation="only_second", max_length=512, padding=True, return_tensors="pt").to(device)
            with torch.no_grad():
                out = model(**enc)
            for k, r in enumerate(chunk):
                s, e = out.start_logits[k].float(), out.end_logits[k].float()
                seq = enc.sequence_ids(k)
                ctx = [j for j, t in enumerate(seq) if t == 1]
                null = float(s[0] + e[0])
                best = -1e9
                if ctx:
                    lo, hi = ctx[0], ctx[-1]
                    top_s = torch.topk(s[lo:hi + 1], min(20, hi - lo + 1)).indices + lo
                    top_e = torch.topk(e[lo:hi + 1], min(20, hi - lo + 1)).indices + lo
                    for x in top_s.tolist():
                        for y in top_e.tolist():
                            if x <= y < x + 30:
                                best = max(best, float(s[x] + e[y]))
                fh.write(json.dumps({"id": r["id"], "pred": "sufficient" if best > null else "insufficient",
                                     "score": round(best - null, 3), "detector": f"{a.kind}:{a.model.split('/')[-1]}"}) + "\n")
            fh.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=["squad2", "llm-binary", "llm-three", "squad2-hop", "llm-binary-hop"], required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--dtype", default="bfloat16" if torch.cuda.is_available() else "float32")
    ap.add_argument("--max-length", type=int, default=3072)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dst = os.path.join(a.out, f"{a.kind}_" + re.sub(r"[^A-Za-z0-9._-]", "_", a.model.rstrip("/").split("/")[-1]) + ".jsonl")
    done = {json.loads(l)["id"] for l in open(dst, encoding="utf-8")} if os.path.exists(dst) else set()
    rows = read(a.test)
    print(f"{a.kind} with {a.model}: {len(rows):,} examples, {len(done):,} already done", flush=True)
    (run_squad2 if a.kind.startswith("squad2") else run_llm)(rows, a, dst, done)
    print(f"predictions in {dst}")


if __name__ == "__main__":
    main()
