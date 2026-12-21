#!/usr/bin/env python3
"""Mark a subset of main items for the robustness check. Adds one field, `robust`, in place; nothing else changes.

    python3 add_robust.py --items full/items_primekg.jsonl full/items_globi.jsonl full/items_wikidata.jsonl

The subset: items whose first hop is named, up to --per-group for each domain and each state of the second hop
(named, family only, silent). Each marked item is asked three more times with both passages:
    p12_shuf   the five entity options in another order (the same order for every model)
    p12_v2     another wording of the instruction
    p12_v3     an instruction that says what to do when the passages do not settle the answer
`robust` holds the reordered options and the letter of the answer in that order.
"""
import argparse
import json
import os
import random
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--per-group", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    files = [p for p in a.items if os.path.exists(p)]
    data = {p: [json.loads(l) for l in open(p, encoding="utf-8")] for p in files}
    groups = defaultdict(list)
    for p in files:
        for it in data[p]:
            it.pop("robust", None)
            if it.get("kind") != "hop1" and it["state_1"] == "named":
                groups[(it["graph"], it["state_2"])].append(it)
    n = 0
    for k in sorted(groups):
        g = sorted(groups[k], key=lambda it: it["id"])
        random.Random(f"{a.seed}-{k}").shuffle(g)
        for it in g[:a.per_group]:
            rng = random.Random(f"{a.seed}-{it['id']}")
            ent = it["options"][:-1]
            for _ in range(20):                         # an order that moves the answer to another letter
                order = rng.sample(range(len(ent)), len(ent))
                if order.index(ent.index(it["c"])) != ent.index(it["c"]):
                    break
            opts = [ent[i] for i in order] + [it["options"][-1]]
            it["robust"] = {"options": opts, "answer": "ABCDEF"[opts.index(it["c"])]}
            n += 1
        print(f"  {k[0]:<10} second hop {k[1]:<7} marked {min(len(g), a.per_group):>3} of {len(g)}")
    for p in files:
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            for it in data[p]:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")
        os.replace(tmp, p)
    print(f"marked {n} items for the robustness check")


if __name__ == "__main__":
    main()
