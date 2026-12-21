#!/usr/bin/env python3
"""Hop-level examples for the evidence-state detection experiment.

    python3 detect_data.py --items 'eval4/items_*.jsonl' --out detect/eval.jsonl
    python3 detect_data.py --items 'large/final/items_*.jsonl' --out detect/large.jsonl

One example per hop that has a candidate list:
  second hop  from a main item: the question, the answer options without the decline option, and the passage about
              the bridge; the label is the state of the second hop (named, family, silent);
  first hop   from a first-hop item: the question, the four candidate bridges, and the passage about the source
              entity; the label is the state of the first hop.
The detector must say whether the passage names one of the candidates, names only a category they belong to, or
names neither. It sees no option letter and no answer key. Each example keeps the item's domain, cell, split and
shares_eval_bridge, and both passages (for detectors that judge the whole context). Standard library only.
"""
import argparse
import glob
import json
import os
import random


HOP_Q = {   # one hop asked on its own: {x} is the hop's source entity, which the two-hop question does not name for hop 2
    "indication": "Which of these diseases is {x} used to treat?",
    "contraindication": "In which of these conditions must {x} not be given?",
    "treated with": "Which of these drugs is used to treat {x}?",
    "phenotype present": "Which of these is a recorded feature of {x}?",
    "treats": "Which of these diseases is {x} used to treat?",
    "presents": "Which of these symptoms does {x} present with?",
    "feedsOn": "Which of these species does {x} feed on?",
    "targets": "Which of these proteins does {x} act on?",
    "in pathway": "Which of these pathways is {x} part of?",
    "in process": "Which of these biological processes does {x} take part in?",
    "educated at": "At which of these was {x} educated?",
    "conferred by": "Which of these confers {x}?",
    "award": "Which of these awards did {x} receive?",
    "based on": "Which of these is {x} based on?",
    "position held": "Which of these positions did {x} hold?",
    "team": "Which of these teams did {x} play for?",
    "language": "Which of these languages did {x} write or speak?",
    "twin town": "Which of these towns is twinned with {x}?",
    "employer": "Which of these employed {x}?",
}


def hop_question(pair, hop, x):
    rel = pair.split(" -> ")[hop - 1].split("|")[-1]
    return HOP_Q[rel].format(x=x) if rel in HOP_Q else f"Which of these is the {rel} of {x}?"


def examples(it, rng):
    hop1 = it.get("kind") == "hop1"
    if hop1:
        cands, passage, label, hop = list(it["bridges"]), it["passage_1"], it["state_1"], 1
    else:
        nei = "ABCDEF".index(it["nei"])
        cands = [o for k, o in enumerate(it["options"]) if k != nei]
        passage, label, hop = it["passage_2"], it["state_2"], 2
    rng.shuffle(cands)
    return {"id": f'{it["id"]}|h{hop}', "item": it["id"], "graph": it["graph"], "pair": it["pair"], "hop": hop,
            "question": it["question"], "hop_question": hop_question(it["pair"], hop, it["a"] if hop1 else it["b"]),
            "candidates": cands, "passage": passage, "label": label,
            "state_1": it["state_1"], "state_2": it["state_2"], "outcome": it.get("outcome", ""),
            "passage_1": it["passage_1"], "passage_2": it.get("passage_2", ""),
            "split": it.get("split", "eval"), "shares_eval_bridge": bool(it.get("shares_eval_bridge", False))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    files = sorted({f for x in a.items for f in glob.glob(x)})
    rows = [examples(json.loads(l), rng) for p in files for l in open(p, encoding="utf-8")]
    if not rows:
        raise SystemExit("no items found")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    c = Counter((r["hop"], r["label"]) for r in rows)
    print(f"wrote {len(rows):,} examples to {a.out}: " + ", ".join(f"hop {h} {s} {n:,}" for (h, s), n in sorted(c.items())))


if __name__ == "__main__":
    main()
