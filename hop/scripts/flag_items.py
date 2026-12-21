#!/usr/bin/env python3
"""Flag the three kinds of flawed question found in the audit and write the questions without them.

    python3 flag_items.py --items 'eval4/option_check/items_clean/*.jsonl' --globi-flags eval4/globi_check/globi_flags.csv \\
        --out eval4/flagged

Flags: circular (GloBI: circular relation or a plant eating an animal, from globi_direction.py), name_overlap (the
correct option is the only one whose name contains the bridge's name or is contained in it), disambiguation (a passage
is a disambiguation page). Writes flags.csv (item, flags), items_flagged/ (every question, with a "flags" field: the
release copy) and items_noflag/ (the questions with no flag, for a report without them). Standard library only.
"""
import argparse
import csv
import glob
import json
import os
import re
from collections import Counter


def name(x):
    return re.sub(r"^[A-F][.)]\s+", "", str(x)).strip().lower()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--globi-flags", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    circ = set()
    if a.globi_flags and os.path.exists(a.globi_flags):
        for r in csv.DictReader(open(a.globi_flags, encoding="utf-8", newline="")):
            if re.search(r"circular|plant_eater|reversed", r.get("flags", "")):
                circ.add(r["item"])
    else:
        print("note: no GloBI flag file; circular questions are not flagged (bash run_relation.sh globi)")
    for d in ("items_flagged", "items_noflag"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    rows, n, c = [], 0, Counter()
    for p in sorted({f for x in a.items for f in glob.glob(x)}):
        fa = open(os.path.join(a.out, "items_flagged", os.path.basename(p)), "w", encoding="utf-8")
        fn = open(os.path.join(a.out, "items_noflag", os.path.basename(p)), "w", encoding="utf-8")
        for l in open(p, encoding="utf-8"):
            if not l.strip():
                continue
            it = json.loads(l)
            n += 1
            fl = []
            if it["id"] in circ:
                fl.append("circular")
            if it.get("kind") != "hop1":
                b, opts = name(it["b"]), it["options"]
                gold = "ABCDEF".index(it["answer"])
                hits = [i for i, o in enumerate(opts[:5]) if len(name(o)) > 3 and len(b) > 3 and (name(o) in b or b in name(o))]
                if hits == [gold]:
                    fl.append("name_overlap")
            if any(("may refer to" in (it.get(k) or "")[:300] or "may also refer to" in (it.get(k) or "")[:300]) and it.get(st) != "named"
                   for k, st in (("passage_1", "state_1"), ("passage_2", "state_2"))):
                fl.append("disambiguation")
            it["flags"] = fl
            fa.write(json.dumps(it, ensure_ascii=False) + "\n")
            if fl:
                rows.append((it["id"], it["graph"], it.get("kind", "main"), it["state_1"], it.get("state_2", ""), ";".join(fl)))
                for f in fl:
                    c[f] += 1
            else:
                fn.write(l)
        fa.close()
        fn.close()
    with open(os.path.join(a.out, "flags.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["item", "graph", "kind", "state_1", "state_2", "flags"])
        w.writerows(rows)
    print(f"questions: {n:,}; flagged: {len(rows)} ({100 * len(rows) / n:.1f}%): " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    mc = [r for r in rows if r[2] == "main" and r[3] == "named"]
    print("flagged in the main comparison, by second-hop state: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(r[4] for r in mc).items())))
    print(f"wrote {a.out}/flags.csv, items_flagged/ (release copy with a flags field) and items_noflag/")


if __name__ == "__main__":
    main()
