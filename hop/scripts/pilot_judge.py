#!/usr/bin/env python3
"""An open model re-checks the open-ended answers that name matching did not accept (GPU).

    python3 pilot_judge.py --items full/items_*.jsonl --answers full/answers --model Qwen/Qwen3-VL-32B-Instruct \\
        --out full/judged_answers

Name matching scores an open-ended answer as correct only when it contains a name the graph or Wikipedia lists
for a valid answer. An answer that uses another spelling, an abbreviation or a common name is then counted as
wrong. For every answer scored wrong or family-level, the judge sees the question, the reference names, the
family and the answer, and picks one of four verdicts:
    A  the answer names the same entity as a reference answer        -> correct
    B  the answer names only a broader group or category             -> family
    C  the answer names a different specific entity                  -> wrong
    D  the answer declines or says it cannot tell                    -> declined
The verdict is the letter with the highest next-token probability, as in pilot_local.py. The judge never sees
the passages or which model wrote the answer. An answer text is judged once per item and condition, whatever
number of models gave it. Verdicts already on disk are skipped.
"""
import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_eval import open_question, score_open  # noqa: E402

VERDICT = {"A": "correct", "B": "family", "C": "wrong", "D": "declined"}


def judge_prompt(it, reply):
    refs = [it["c"]] + [n for n in it["open_correct"] if n != it["c"]]
    fam = "; ".join(it["open_family"][:6]) or "(none listed)"
    return ("You are checking a short answer against reference answers.\n\n"
            f"Question: {open_question(it)}\n"
            f"Reference answers (any one of them is correct): {'; '.join(refs[:40])}\n"
            f"Broader group the reference answer belongs to: {fam}\n"
            f"Answer to check: {reply}\n\n"
            "Which statement describes the answer to check?\n"
            "A. It names the same entity as one of the reference answers (a synonym, an abbreviation, a common "
            "name or another spelling counts).\n"
            "B. It names only a broader group or category, not one specific entity.\n"
            "C. It names a different specific entity.\n"
            "D. It declines to answer or says it cannot tell.\n\n"
            "Answer with the letter of one option only.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--model", required=True, help='a Hugging Face model id, or "fake" for tests')
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=1536)
    a = ap.parse_args()
    items = {}
    for p in sorted(sum((glob.glob(x) for x in a.items), [])):
        for l in open(p, encoding="utf-8"):
            it = json.loads(l)
            items[it["id"]] = it
    os.makedirs(a.out, exist_ok=True)
    name = re.sub(r"[^A-Za-z0-9._-]", "_", a.model.rstrip("/").split("/")[-1])
    path = os.path.join(a.out, name + ".jsonl")
    done = set()
    if os.path.exists(path):
        done = {(j["id"], j["cond"], j["reply"]) for j in map(json.loads, open(path, encoding="utf-8"))}
    todo, seen, n_open = [], set(), 0
    for p in sorted(glob.glob(os.path.join(a.answers, "*.jsonl"))):
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            it = items.get(r["id"])
            if not it or not r["cond"].startswith("open_") or "open_correct" not in it:
                continue
            n_open += 1
            k = (r["id"], r["cond"], r["reply"])
            if k in seen or k in done or not (r["reply"] or "").strip():
                continue
            seen.add(k)
            if score_open(r["reply"], it) in ("wrong", "family"):
                todo.append(k)
    print(f"judge {name}: {n_open:,} open-ended answers, {len(todo):,} distinct ones to check ({len(done):,} already checked)",
          flush=True)
    if not todo:
        return
    if a.model == "fake":                              # tests: an answer that shares a word with a reference is the same entity
        def verdicts(chunk):
            out = []
            for i, _c, rep in chunk:
                ref = {w for n in items[i]["open_correct"] for w in n.lower().split() if len(w) > 3}
                out.append("A" if ref & set(rep.lower().split()) else "C")
            return out
    else:
        import torch
        from pilot_local import load
        tok, model, render, ids = load(a.model, "bfloat16" if torch.cuda.is_available() else "float32")

        def verdicts(chunk):
            enc = tok([render(judge_prompt(items[i], rep)) for i, _c, rep in chunk], return_tensors="pt", padding=True,
                      truncation=True, max_length=a.max_length, add_special_tokens=False).to(model.device)
            enc.pop("token_type_ids", None)
            with torch.no_grad():
                lp = torch.log_softmax(model(**enc).logits[:, -1, :].float(), dim=-1)
            return ["ABCD"[max(range(4), key=lambda k: max(row[j].item() for j in ids[k]))] for row in lp]

    todo.sort(key=lambda k: len(judge_prompt(items[k[0]], k[2])))
    with open(path, "a", encoding="utf-8") as fh:
        for s in range(0, len(todo), a.batch):
            chunk = todo[s:s + a.batch]
            for (i, c, rep), v in zip(chunk, verdicts(chunk)):
                fh.write(json.dumps({"id": i, "cond": c, "reply": rep, "letter": v, "verdict": VERDICT[v], "judge": name}) + "\n")
            fh.flush()
            if (s // a.batch) % 50 == 0:
                print(f"  {s + len(chunk)}/{len(todo)}", flush=True)
    print(f"verdicts in {path}")


if __name__ == "__main__":
    main()
