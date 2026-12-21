#!/usr/bin/env python3
"""Single-hop versions of the main questions.

    python3 make_onehop.py --items 'eval4/option_check/items_clean/*.jsonl' --out eval4/onehop/items_onehop.jsonl

Every main (two-hop) question is rewritten so that it names the bridge and needs the second passage only:

    two-hop     Which award did the director of War of the Worlds (2005 film) receive?     passages 1 and 2
    single-hop  Which of these awards did Steven Spielberg receive?                         passage 2 only

The options, the answer letter, the passage text and both hop labels are unchanged, and the id is kept, so the two
versions of a question can be compared one to one. The rewritten question uses the one-hop wording the detectors are
trained on (detect_data.hop_question). In the output the bridge sits in field `a` and its passage in `passage_1`, so
pilot_local.py asks it with the existing conditions: p1 (the passage, shown as "Passage 1 (about <bridge>)") and
closed (no passage). Standard library only.
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detect_data import hop_question  # noqa: E402

DROP = ("rag", "rag_dense", "rag_iter", "agent", "robust", "resolve", "pool", "open_correct", "bridges")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out, skipped, cells = [], Counter(), Counter()
    for p in sorted({f for x in a.items for f in glob.glob(x)}):
        for l in open(p, encoding="utf-8"):
            if not l.strip():
                continue
            it = json.loads(l)
            if it.get("kind") == "hop1":
                skipped["first-hop question"] += 1
                continue
            b = (it.get("b") or "").strip()
            if not b or not it.get("passage_2") or " -> " not in it.get("pair", ""):
                skipped["no bridge name, second passage or relation pair"] += 1
                continue
            new = {k: v for k, v in it.items() if k not in DROP}
            new.update(two_hop_question=it["question"], question=hop_question(it["pair"], 2, b), a_two_hop=it["a"], a=b,
                       passage_1_two_hop=it["passage_1"], passage_1=it["passage_2"], onehop=True)
            out.append(new)
            cells[(it["graph"], it["state_2"])] += 1
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in out)
    print(f"{len(out)} single-hop questions -> {a.out}")
    for k, v in skipped.items():
        print(f"  left out: {v} ({k})")
    print("\nby domain and second-hop state (named = entity-level, family = category-level, silent = absent)")
    for g in sorted({g for g, _ in cells}):
        print(f"  {g:10s} " + "  ".join(f"{s} {cells[(g, s)]:4d}" for s in ("named", "family", "silent")))
    print("\nthree examples")
    seen = set()
    for r in out:
        if r["graph"] in seen:
            continue
        seen.add(r["graph"])
        print(f"  [{r['graph']}, second hop {r['state_2']}]\n    two-hop:    {r['two_hop_question']}\n    single-hop: {r['question']}")
        if len(seen) == 3:
            break


if __name__ == "__main__":
    main()
