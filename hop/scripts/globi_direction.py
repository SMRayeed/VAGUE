#!/usr/bin/env python3
"""GloBI relation direction check: flags GloBI items whose chain may run the wrong way, writes a copy of the
items without them, and (with --answers) the paper's report on that copy.

    python3 globi_direction.py --items 'eval4/items_*.jsonl' --work work/globi --out eval4/globi_check \\
        [--answers eval4/answers] [--relation eval4/audit/relation/relation_model.jsonl]

A chain A -r1-> B -r2-> C is flagged when, for either hop (X feeds on Y):
  circular     the answer is the source (C = A) or the bridge (C = B)
  mutual       GloBI also records the reverse feeding edge (Y feeds on X), so the direction is in doubt
  plant eater  the feeding side X is a plant (by the GloBI taxonomy), other than a known carnivorous plant genus
  reversed     (with --relation) the model classifier found the passage states the relation the other way round
Feeding relations: eats, preysOn, feedsOn; parasiteOf counts with the host as Y.
Writes globi_flags.csv (one row per flagged item), items_clean/ (all items, without the GloBI items carrying a flag
in --drop; mutual alone is kept by default, since some species do feed on each other) and, with --answers,
report_clean.txt from pilot_eval.py on the clean items.
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict

FEED = {"eats", "preysOn", "feedsOn", "parasiteOf"}
PLANT = {"plantae", "viridiplantae", "streptophyta", "embryophyta", "tracheophyta", "spermatophyta", "magnoliophyta",
         "magnoliopsida", "liliopsida", "pinopsida", "polypodiopsida", "bryophyta", "angiospermae", "chlorophyta"}
CARNIVOROUS = {"drosera", "nepenthes", "sarracenia", "dionaea", "utricularia", "pinguicula", "darlingtonia",
               "heliamphora", "cephalotus", "aldrovanda", "genlisea", "byblis", "drosophyllum", "roridula"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--work", required=True, help="the GloBI work folder (edges.csv, parents_taxon.csv)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--answers", default="")
    ap.add_argument("--judged", default="")
    ap.add_argument("--relation", default="")
    ap.add_argument("--drop", default="circular,plant_eater,reversed",
                    help="flags that remove an item from the clean copy (mutual is reported but kept by default)")
    a = ap.parse_args()
    drop = {x.strip() for x in a.drop.split(",") if x.strip()}
    files = sorted({f for x in a.items for f in glob.glob(x)})
    items = [(f, json.loads(l)) for f in files for l in open(f, encoding="utf-8") if l.strip()]
    low = str.lower
    feeds = set()
    for r in csv.DictReader(open(os.path.join(a.work, "edges.csv"), encoding="utf-8")):
        if r["relation"] in FEED:
            feeds.add((low(r["source"]), low(r["target"])))
    parent = defaultdict(set)
    for r in csv.DictReader(open(os.path.join(a.work, "parents_taxon.csv"), encoding="utf-8")):
        parent[low(r["child"])].add(low(r["parent"]))

    def lineage(x, depth=40):
        seen, front = set(), {low(x)}
        for _ in range(depth):
            front = {p for n in front for p in parent.get(n, ())} - seen
            if not front:
                break
            seen |= front
        return seen

    def plant(x):
        lin = lineage(x)
        genus = low(x).split()[0] if x else ""
        return bool(lin & PLANT) and genus not in CARNIVOROUS and not (lin & CARNIVOROUS)

    rev = {}
    if a.relation and os.path.exists(a.relation):
        for l in open(a.relation, encoding="utf-8"):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            rev[r["item"]] = [h for h in ("hop1_relation", "hop2_relation") if r.get(h) == "reversed"]

    flags = {}
    for _f, it in items:
        if it["graph"] != "globi":
            continue
        pr = it.get("pair") or ""
        pr = [x.strip() for x in pr.split(" -> ")] if isinstance(pr, str) else list(pr)
        r1, r2 = (pr + ["", ""])[:2]
        f = []
        A, B, C = it["a"], it["b"], it["c"]
        if low(C) in (low(A), low(B)):
            f.append("circular")
        for hop, (x, y, rel) in enumerate(((A, B, r1), (B, C, r2)), 1):
            if rel not in FEED:
                continue
            if (low(y), low(x)) in feeds:
                f.append(f"mutual{hop}")
            if rel != "parasiteOf" and plant(x):
                f.append(f"plant_eater{hop}")
        for h in rev.get(it["id"], []):
            f.append("reversed" + h[3])
        if f:
            flags[it["id"]] = f
    dropped = lambda i: any(x.rstrip("12") in drop for x in flags.get(i, []))  # noqa: E731
    os.makedirs(os.path.join(a.out, "items_clean"), exist_ok=True)
    with open(os.path.join(a.out, "globi_flags.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["item", "kind", "state_1", "state_2", "source_A", "bridge_B", "answer_C", "relations", "flags"])
        for _f, it in items:
            if it["id"] in flags:
                w.writerow([it["id"], it.get("kind", "main"), it["state_1"], it["state_2"], it["a"], it["b"], it["c"],
                            it.get("pair") if isinstance(it.get("pair"), str) else " / ".join(it.get("pair") or []), " ".join(flags[it["id"]])])
    for f in files:
        with open(os.path.join(a.out, "items_clean", os.path.basename(f)), "w", encoding="utf-8") as fh:
            for f2, it in items:
                if f2 == f and not dropped(it["id"]):
                    fh.write(json.dumps(it) + "\n")
    gl = [it for _f, it in items if it["graph"] == "globi"]
    print(f"GloBI items: {len(gl):,}; flagged: {len(flags):,} ({100 * len(flags) / max(1, len(gl)):.1f}%)")
    c = Counter(x for v in flags.values() for x in {y.rstrip("12") for y in v})
    for k, n in c.most_common():
        print(f"  {k:<14}{n:>6} items")
    print("flagged, by kind and second-hop state:")
    for (k, s), n in sorted(Counter((it.get("kind", "main"), it["state_2"]) for it in gl if it["id"] in flags).items()):
        tot = sum(1 for x in gl if x.get("kind", "main") == k and x["state_2"] == s)
        print(f"  {k:<6}{s:<8}{n:>6} of {tot:,}")
    nd = sum(1 for i in flags if dropped(i))
    print(f"left out of items_clean: {nd:,} GloBI items with a flag in {sorted(drop)}")
    print(f"wrote {a.out}/globi_flags.csv and {a.out}/items_clean/")
    if a.answers:
        here = os.path.dirname(os.path.abspath(__file__))
        cmd = [sys.executable, os.path.join(here, "pilot_eval.py"), "report", "--items"] + \
              sorted(glob.glob(os.path.join(a.out, "items_clean", "*.jsonl"))) + \
              ["--answers", a.answers, "--out", os.path.join(a.out, "report_clean.txt")] + \
              (["--judged", a.judged] if a.judged else [])
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        print(f"report on the clean items: {a.out}/report_clean.txt")


if __name__ == "__main__":
    main()
