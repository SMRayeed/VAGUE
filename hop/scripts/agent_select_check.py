#!/usr/bin/env python3
"""Does a new agent run get the same questions as the agents already on disk? Repeats agent_react.py's selection
(main questions, entity-level first hop, --per-cell per domain and second-hop state, the same seed) and compares it with
the question ids in an existing answer file. Reads files only; asks nothing.

    python3 agent_select_check.py --items 'eval4/items_*.jsonl' --work-roots ARA/work MAIN/work --agent eval4/agent
"""
import argparse
import glob
import json
import os
import random
import sys
from collections import Counter


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--work-roots", nargs="*", default=[])
    ap.add_argument("--agent", required=True, help="folder of the agents' answers")
    ap.add_argument("--per-cell", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--new", default="claude-opus-5-5", help="file name of the run to check (it may not exist yet)")
    a = ap.parse_args()
    items = [json.loads(l) for p in sorted({f for x in a.items for f in glob.glob(x)}) for l in open(p, encoding="utf-8") if l.strip()]
    if not items:
        sys.exit(f"no items match {a.items}")
    work = {}
    for g in sorted({it["graph"] for it in items}):
        for r in a.work_roots:
            if g not in work and os.path.isdir(os.path.join(r, g)):
                work[g] = os.path.join(r, g)
    rng = random.Random(a.seed)
    cells = {}
    for it in items:
        if it.get("kind") != "hop1" and it["state_1"] == "named" and it["graph"] in work:
            cells.setdefault((it["graph"], it["state_2"]), []).append(it)
    pick = []
    for k in sorted(cells):
        pool = sorted(cells[k], key=lambda it: it["id"])
        pick += rng.sample(pool, min(a.per_cell, len(pool)))
    sel = {it["id"] for it in pick}
    print(f"selection with --per-cell {a.per_cell}, seed {a.seed}: {len(sel)} questions")
    for (g, s), n in sorted(Counter((it["graph"], it["state_2"]) for it in pick).items()):
        print(f"  {g:<12}{s:<8}{n:>4}")
    ref = {}
    for p in sorted(glob.glob(os.path.join(a.agent, "*.jsonl"))):
        name = os.path.basename(p)[:-6]
        if name.startswith("claude-") or name.startswith("gpt-"):
            continue
        ids = set()
        for l in open(p, encoding="utf-8"):
            try:
                ids.add(json.loads(l)["id"])
            except (ValueError, KeyError):
                pass
        ref[name] = ids
    if not ref:
        sys.exit(f"no open-model agent answers in {a.agent} to compare with")
    common = set.intersection(*ref.values())
    print(f"\nopen-model agents on disk: {len(ref)}; questions all of them answered: {len(common)}")
    for name, ids in sorted(ref.items()):
        print(f"  {name:<44}{len(ids):>5}")
    miss, extra = common - sel, sel - common
    if not miss and not extra:
        print(f"\nMATCH: the new run asks exactly the {len(sel)} questions every open-model agent answered.")
        return
    print(f"\nNO MATCH: {len(miss)} shared questions are not selected, {len(extra)} selected questions are not shared.")
    print("The items or the work folders have changed since the open-model agents ran. Do not submit; send this output.")
    sys.exit(1)


if __name__ == "__main__":
    main()
