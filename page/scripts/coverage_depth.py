#!/usr/bin/env python3
"""Coverage of the family list against its length, by ontology depth (no model).

    cd work && python3 ../scripts/coverage_depth.py --out ../results/coverage_depth.txt

For each depth d, the family is the narrowest ancestor of the answer within d levels that the page names, and the
list is every member of that family down d levels. One row per depth and per cap on the list length: how many
family-only edges have such a family, how often the list holds the answer, and how long the list is. The edges
are counted against the paper's set (depth 2), so the rows are comparable.
"""
import argparse
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ext_common import World, add_args, boot_ci, pct, key_of, Out


def main():
    ap = add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--depths", default="1,2,3,4")
    ap.add_argument("--caps", default="8,16,32,64,0", help="list length caps; 0 = no cap")
    ap.add_argument("--csv", default="")
    a = ap.parse_args()
    w, say = World(a), Out(a.out)
    base = {key_of(it): it for it in w.items(2)}
    say(f"{len(base)} family-only edges (the paper's set: an ancestor within 2 levels is named on the page)")
    say("\n=== 1. Coverage and list length by depth (no cap on the list)")
    say(f"{'depth':>5s} {'edges with a family':>20s} {'list holds the answer':>24s} {'any true answer':>20s} {'length: median':>15s} {'mean':>7s} {'90th pct':>9s}")
    rows = []
    per_depth = {}
    for d in [int(x) for x in a.depths.split(",")]:
        its = {key_of(it): it for it in w.items(d)}
        per_depth[d] = its
        have = [its[k] for k in base if k in its]
        hit, anyt, sizes = [], [], []
        for k in base:
            it = its.get(k)
            if it is None:
                hit.append(0); anyt.append(0); continue
            low = {c.lower() for c in it["full"]}
            hit.append(int(it["tgt"].lower() in low)); anyt.append(int(bool(w.partners[(it["rel"], it["src"])] & low))); sizes.append(len(it["full"]))
        sizes.sort()
        q90 = sizes[int(0.9 * (len(sizes) - 1))] if sizes else 0
        say(f"{d:5d} {len(have):14d} of {len(base):3d} {pct(boot_ci(hit)):>24s} {pct(boot_ci(anyt)):>20s} {statistics.median(sizes) if sizes else 0:15.0f} {statistics.fmean(sizes) if sizes else 0:7.1f} {q90:9d}")
        rows.append({"depth": d, "cap": 0, "edges": len(have), "holds": round(100 * sum(hit) / len(base), 2), "any_true": round(100 * sum(anyt) / len(base), 2),
                     "median": statistics.median(sizes) if sizes else 0, "mean": round(statistics.fmean(sizes), 2) if sizes else 0})
    say("\n=== 2. With a cap on the list length (first members in alphabetical order, as in the paper; % of the paper's edges whose list holds the answer)")
    caps = [int(x) for x in a.caps.split(",")]
    say(f"{'depth':>5s} " + " ".join(f"{('cap ' + str(c)) if c else 'no cap':>10s}" for c in caps) + "   share of lists longer than 64")
    for d, its in per_depth.items():
        cells = []
        for c in caps:
            hit = 0
            for k in base:
                it = its.get(k)
                if it is not None:
                    lst = it["full"][:c] if c else it["full"]
                    hit += it["tgt"].lower() in {x.lower() for x in lst}
            cells.append(f"{100 * hit / len(base):9.1f}%")
            if c:
                rows.append({"depth": d, "cap": c, "edges": len(its), "holds": round(100 * hit / len(base), 2)})
        over = sum(len(its[k]["full"]) > 64 for k in base if k in its)
        say(f"{d:5d} " + " ".join(cells) + f"   {100 * over / len(base):5.1f}%")
    say("\n=== 3. The family that is expanded: how far above the answer it sits (depth 2 and 3)")
    for d in (2, 3):
        its = per_depth.get(d)
        if not its:
            continue
        lv = {}
        for k in base:
            it = its.get(k)
            if it is None:
                continue
            for L in range(1, d + 1):
                if it["fam"] in w.ancestors(it["tgt"], L):
                    lv[L] = lv.get(L, 0) + 1
                    break
        say(f"  depth {d}: " + ", ".join(f"{n} edges use a family {L} level{'s' if L > 1 else ''} up" for L, n in sorted(lv.items())))
    if a.csv:
        import csv
        keys = ["depth", "cap", "edges", "holds", "any_true", "median", "mean"]
        with open(a.csv, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    say.close()


if __name__ == "__main__":
    main()
