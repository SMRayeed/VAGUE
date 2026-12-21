#!/usr/bin/env python3
"""Three checks on the answers already on disk (no models are run).

    python3 extra_checks.py --items "full/items_*.jsonl" --answers full/answers

1. Consensus on underdetermined items. With both passages, how many of the models pick the right option on each
   family-only item that a lookup cannot confirm? If the passages held no cue beyond the family, models would
   agree on the right letter about as rarely as on any one sibling. Many items where most models agree on the
   right letter point to cues in the passages (or shared knowledge).
2. Which Wikidata chains carry it: precision on answered underdetermined items, per chain type.
3. Model size: the second-hop drop and the family-against-silent wrong-answer gap per model, ordered by size.
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SIZE = {"Qwen2.5-7B-Instruct": 7, "InternVL3_5-8B-HF": 8, "Qwen3-VL-8B-Instruct": 8, "Llama-3.2-11B-Vision-Instruct": 11,
        "gemma-3-12b-it": 12, "Qwen2.5-14B-Instruct": 14, "Mistral-Small-3.1-24B-Instruct-2503": 24,
        "gemma-3-27b-it": 27, "Qwen3-VL-32B-Instruct": 32}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--answers", required=True)
    a = ap.parse_args()
    items = {}
    for p in sorted(sum((glob.glob(x) for x in a.items), [])):
        for l in open(p, encoding="utf-8"):
            it = json.loads(l)
            items[it["id"]] = it
    picks = defaultdict(dict)                     # (id, cond) -> {model: result}
    for p in sorted(glob.glob(os.path.join(a.answers, "*.jsonl"))):
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            it = items.get(r["id"])
            if not it or r["cond"].startswith("open_") or r["cond"] not in ("p12", "closed"):
                continue
            res = "correct" if r["pick"] == it["answer"] else "declined" if r["pick"] == it["nei"] else "wrong"
            picks[(r["id"], r["cond"])][r["model"]] = res
    models = sorted({m for v in picks.values() for m in v})
    nm = len(models)

    def lab(it):
        if it["outcome"] == "answerable":
            return "named"
        if it["outcome"] == "unanswerable":
            return "silent"
        return "confirmable" if it.get("resolve_gold") else "underdetermined"

    mains = [it for it in items.values() if it.get("kind") != "hop1"]
    print(f"=== 1. Consensus with both passages: models (of {nm}) picking the right option, per item")
    print(f"{'domain':<10}{'label':<17}{'items':>6}" + "".join(f"{f'>={k}':>7}" for k in (1, 3, 5, 7))
          + f"{'  all wrong or declined':>24}{'  >=5 right, not known closed-book':>36}")
    for g in sorted({it["graph"] for it in mains}):
        for L in ("named", "confirmable", "underdetermined", "silent"):
            its = [it for it in mains if it["graph"] == g and lab(it) == L]
            if not its:
                continue
            k = [sum(v == "correct" for v in picks[(it["id"], "p12")].values()) for it in its]
            kc = [sum(v == "correct" for v in picks[(it["id"], "closed")].values()) for it in its]
            n = len(its)
            print(f"{g:<10}{L:<17}{n:>6}" + "".join(f"{100 * sum(x >= t for x in k) / n:>6.0f}%" for t in (1, 3, 5, 7))
                  + f"{100 * sum(x == 0 for x in k) / n:>23.0f}%"
                  + f"{100 * sum(x >= 5 and c <= 1 for x, c in zip(k, kc)) / n:>35.0f}%")
    print("Read underdetermined against confirmable and silent: an underdetermined row close to confirmable means the "
          "passages carry cues a lookup does not test.")

    print("\n=== 2. Underdetermined items by chain type (Wikidata-based domains): precision when the model answers")
    print(f"{'chain':<46}{'items':>6}{'answers':>9}{'answered':>10}{'precision':>11}")
    by = defaultdict(Counter)
    for it in mains:
        if "|" in it["pair"] and lab(it) == "underdetermined":
            for v in picks[(it["id"], "p12")].values():
                by[it["pair"]][v] += 1
            by[it["pair"]]["_items"] += 1
    for pair, c in sorted(by.items(), key=lambda x: -x[1]["_items"]):
        n = c["correct"] + c["wrong"] + c["declined"]
        ans = c["correct"] + c["wrong"]
        if n:
            print(f"{pair[:45]:<46}{c['_items']:>6}{n:>9}{100 * ans / n:>9.0f}%{(100 * c['correct'] / ans if ans else float('nan')):>10.0f}%")

    print("\n=== 3. By model size (second hop, both passages, first hop named)")
    print(f"{'model':<38}{'size (B)':>9}{'precision named':>17}{'family':>9}{'drop':>8}{'wrong, fam - sil':>18}")
    for m in sorted(models, key=lambda m: (SIZE.get(m, 99), m)):
        c = {s: Counter() for s in ("named", "family", "silent")}
        for it in mains:
            if it["state_1"] == "named" and it["state_2"] in c:
                v = picks[(it["id"], "p12")].get(m)
                if v:
                    c[it["state_2"]][v] += 1
        prec = lambda x: 100 * x["correct"] / max(1, x["correct"] + x["wrong"])   # noqa: E731
        wr = lambda x: 100 * x["wrong"] / max(1, sum(x.values()))                 # noqa: E731
        print(f"{m:<38}{SIZE.get(m, ''):>9}{prec(c['named']):>16.1f}%{prec(c['family']):>8.1f}%"
              f"{prec(c['named']) - prec(c['family']):>+8.1f}{wr(c['family']) - wr(c['silent']):>+18.1f}")


if __name__ == "__main__":
    main()
