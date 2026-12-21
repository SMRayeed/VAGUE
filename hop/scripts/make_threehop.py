#!/usr/bin/env python3
"""Three-hop questions joined from two-hop questions that already exist. No new page, label or option is made.

    python3 make_threehop.py --items 'eval4/option_check/items_clean/*.jsonl' --out eval4/threehop/items_threehop.jsonl

Two main questions X = (A -> B -> C) and Y = (B -> C -> D) that share the hop B -> C give the chain A -> B -> C -> D:

    passage 1   page of A   (X's first passage)    hop A -> B   label: X's first-hop state
    passage 2   page of B   (X's second passage)   hop B -> C   label: X's second-hop state
    passage 3   page of C   (Y's second passage)   hop C -> D   label: Y's second-hop state

The options, answer and decline option are Y's. The question is Y's question with the name of B replaced by a
description of B through A ("the director of A"), so neither B nor C is named. Y on its own is the two-hop version of the
same final hop, and Y's single-hop version (run_hops.sh) is the one-hop version, so the same final hop can be compared
at one, two and three hops.

A chain is kept only when: the two questions label the shared hop the same way; A, B, C and D are four different
entities; no option is named in passage 1 or passage 2; and Y's question contains the name of B. At most --per-y chains
are kept for one Y. The output is asked by pilot_local.py with the existing condition `pool` (three passages) and
`closed` (no passage). Standard library only.
"""
import argparse
import glob
import json
import os
import re
from collections import Counter, defaultdict

DESC = {   # B described through A, by the first relation of X
    "indication": "the disease that {a} is used to treat",
    "treats": "the disease that {a} is used to treat",
    "contraindication": "the condition in which {a} must not be given",
    "treated with": "the drug that is used to treat {a}",
    "feedsOn": "the food species of {a}",
    "targets": "the protein that {a} acts on",
    "team": "a team that {a} played for",
    "employer": "the employer of {a}",
    "educated at": "the institution where {a} was educated",
    "based on": "the work that {a} is based on",
    "position held": "the position held by {a}",
    "twin town": "the twin town of {a}",
}


def named_in(text, name):
    name = re.sub(r"\s+", " ", name or "").strip().lower()
    if len(name) < 4:
        return False
    return re.search(r"(?<![a-z0-9])" + r"\s+".join(re.escape(w) for w in name.split()) + r"s?(?![a-z0-9])", (text or "").lower()) is not None


def rel(pair, hop):
    return pair.split(" -> ")[hop - 1].split("|")[-1]


def compose(y_question, b, a, r1):
    if b not in y_question:
        return None
    d = DESC.get(r1, "the " + r1 + " of {a}").format(a=a)
    q = y_question.replace(b, d, 1)
    return q[0].upper() + q[1:]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-y", type=int, default=2)
    a = ap.parse_args()
    items = []
    for p in sorted({f for x in a.items for f in glob.glob(x)}):
        for l in open(p, encoding="utf-8"):
            if l.strip():
                it = json.loads(l)
                if it.get("kind") != "hop1" and it.get("b") and it.get("c") and " -> " in it.get("pair", ""):
                    items.append(it)
    by_bc = defaultdict(list)
    for x in items:
        by_bc[(x["graph"], x["b"], x["c"])].append(x)
    out, why, cells = [], Counter(), Counter()
    for y in sorted(items, key=lambda r: r["id"]):
        kept = 0
        for x in sorted(by_bc.get((y["graph"], y["a"], y["b"]), []), key=lambda r: r["id"]):
            if len({x["a"], x["b"], y["b"], y["c"]}) < 4:
                why["an entity repeats in the chain"] += 1
                continue
            if x["state_2"] != y["state_1"]:
                why["the two questions label the shared hop differently"] += 1
                continue
            nei = "ABCDEF".index(y["nei"])
            opts = [o for k, o in enumerate(y["options"]) if k != nei]
            if any(named_in(x["passage_1"], o) or named_in(x["passage_2"], o) for o in opts):
                why["an option is named in passage 1 or 2"] += 1
                continue
            q = compose(y["question"], y["a"], x["a"], rel(x["pair"], 1))
            if not q:
                why["Y's question does not contain the name of B"] += 1
                continue
            if kept >= a.per_y:
                why[f"more than {a.per_y} chains for one final hop"] += 1
                continue
            kept += 1
            out.append({"id": f"3hop-{y['id']}-{kept}", "graph": y["graph"], "kind": "main", "threehop": True, "x_id": x["id"], "y_id": y["id"],
                        "a": x["a"], "b": x["b"], "c2": y["b"], "c": y["c"], "pair": x["pair"] + " -> " + y["pair"].split(" -> ")[1],
                        "question": q, "two_hop_question": y["question"], "options": y["options"], "answer": y["answer"], "nei": y["nei"],
                        "state_1": x["state_1"], "state_2": x["state_2"], "state_3": y["state_2"],
                        "passage_1": x["passage_1"], "passage_2": x["passage_2"], "pool": [x["passage_2"], y["passage_2"]]})
            cells[(y["graph"], y["state_2"])] += 1
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in out)
    print(f"{len(out)} three-hop questions over {len({r['y_id'] for r in out})} final hops -> {a.out}")
    for k, v in why.most_common():
        print(f"  left out: {v} ({k})")
    print("\nby domain and final-hop state (named = entity-level, family = category-level, silent = absent)")
    for g in sorted({g for g, _ in cells}):
        print(f"  {g:10s} " + "  ".join(f"{s} {cells[(g, s)]:4d}" for s in ("named", "family", "silent")))
    n = Counter(sum(s != "named" for s in (r["state_1"], r["state_2"])) for r in out)
    print("earlier hops that are not entity-level: " + ", ".join(f"{k}: {n[k]}" for k in (0, 1, 2)))
    print("\nexamples, one per relation chain (read these before submitting)")
    seen = set()
    for r in out:
        if r["pair"] in seen or len(seen) >= 12:
            continue
        seen.add(r["pair"])
        print(f"  [{r['graph']}] {r['a']} -> {r['b']} -> {r['c2']} -> {r['c']}\n    {r['question']}")


if __name__ == "__main__":
    main()
