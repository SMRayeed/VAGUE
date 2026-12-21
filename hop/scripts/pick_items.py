#!/usr/bin/env python3
"""Copy the questions whose id is listed in a field of another file: the two-hop questions that three-hop chains end in.

    python3 pick_items.py --items 'large/final/*.jsonl' 'eval4/option_check/items_clean/*.jsonl' \\
        --ids-from eval4/threehop/items_threehop_large.jsonl --field y_id --out eval4/threehop/items_final_hops.jsonl
"""
import argparse
import glob
import json
import os


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--ids-from", required=True)
    ap.add_argument("--field", default="y_id")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    want = {json.loads(l)[a.field] for l in open(a.ids_from, encoding="utf-8") if l.strip()}
    out, seen, clash = [], set(), 0
    for p in sorted({f for x in a.items for f in glob.glob(x)}):
        for l in open(p, encoding="utf-8"):
            if l.strip():
                it = json.loads(l)
                if it.get("id") in seen and it.get("kind") != "hop1":
                    clash += 1
                if it.get("id") in want and it["id"] not in seen and it.get("kind") != "hop1":
                    seen.add(it["id"])
                    out.append({k: v for k, v in it.items() if k not in ("rag", "rag_dense", "rag_iter", "agent", "robust", "resolve", "pool", "open_correct")})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in out)
    print(f"{len(out)} of {len(want)} questions -> {a.out}")
    if clash:
        raise SystemExit(f"STOP: {clash} question ids occur more than once in the source files; the final hops cannot be matched by id")


if __name__ == "__main__":
    main()
