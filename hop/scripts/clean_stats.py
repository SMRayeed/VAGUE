#!/usr/bin/env python3
"""Counts and passage lengths on the cleaned questions. Standard library only.

    python3 clean_stats.py --items 'eval4/option_check/items_clean/*.jsonl' --all 'eval4/items_*.jsonl' --out stats.txt

1. Main questions by domain and cell (first hop / second hop state), and first-hop questions by first-hop state.
2. Questions removed by the option check, by domain and by the state of the hop under test.
3. Length of the two passages by evidence state (characters and words: mean and median), and the share of passages
   at the 1,500-character cap.
"""
import argparse
import glob
import json
from collections import Counter, defaultdict
from statistics import mean, median

ST = (("named", "E"), ("family", "C"), ("silent", "A"))
NAME = {"named": "entity-level", "family": "category-level", "silent": "absent"}


def load(pats):
    out = {}
    for p in sorted({f for x in pats for f in glob.glob(x)}):
        for l in open(p, encoding="utf-8"):
            if l.strip():
                it = json.loads(l)
                out[it["id"]] = it
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--all", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = load(a.items)
    full = load(a.all) if a.all else {}
    main_q = [it for it in items.values() if it.get("kind") != "hop1"]
    hop1 = [it for it in items.values() if it.get("kind") == "hop1"]
    gs = sorted({it["graph"] for it in items.values()})
    out = [f"=== 1. Cleaned questions: {len(items):,} ({len(main_q):,} main, {len(hop1):,} first-hop)"]
    cells = [(s1, s2) for s1, _ in ST for s2, _ in ST]
    out.append(f"{'domain':<12}" + "".join(f"{a1 + '/' + a2:>6}" for (_, a1) in ST for (_, a2) in ST) + f"{'total':>8}")
    c = Counter((it["graph"], it["state_1"], it["state_2"]) for it in main_q)
    for g in gs + ["all"]:
        row = [sum(c[(x, s1, s2)] for x in (gs if g == "all" else [g])) for s1, s2 in cells]
        out.append(f"{g:<12}" + "".join(f"{n:>6}" for n in row) + f"{sum(row):>8}")
    h = Counter((it["graph"], it["state_1"]) for it in hop1)
    out.append("first-hop questions by state of the first hop (E / C / A): " +
               "; ".join(f"{g} " + " / ".join(str(h[(g, s)]) for s, _ in ST) for g in gs) +
               "; all " + " / ".join(str(sum(h[(g, s)] for g in gs)) for s, _ in ST))
    lab = Counter()
    for it in main_q:
        o = it.get("outcome", "")
        k = ("entity-level" if o == "answerable" else "absent" if o == "unanswerable"
             else "lookup-resolvable" if it.get("resolve_gold") else "underdetermined")
        lab[(it["graph"], k)] += 1
    out.append("main questions by label (entity-level / lookup-resolvable / underdetermined / absent): " +
               "; ".join(f"{g} " + " / ".join(str(lab[(g, k)]) for k in ("entity-level", "lookup-resolvable", "underdetermined", "absent"))
                         for g in gs))
    if full:
        gone = [it for i, it in full.items() if i not in items]
        out.append(f"\n=== 2. Removed by the option check: {len(gone)} of {len(full):,}")
        out.append(f"{'domain':<12}{'kind':<11}" + "".join(f"{NAME[s]:>18}" for s, _ in ST) + f"{'all':>10}")
        for g in gs:
            for kind in ("main", "first-hop"):
                def cnt(pool, s):
                    return sum(1 for it in pool if it["graph"] == g and (it.get("kind") == "hop1") == (kind == "first-hop")
                               and (it["state_1"] if kind == "first-hop" else it["state_2"]) == s)
                cs = [(cnt(gone, s), cnt(full.values(), s)) for s, _ in ST]
                out.append(f"{g:<12}{kind:<11}" + "".join(f"{f'{x} of {n}':>18}" for x, n in cs)
                           + f"{f'{sum(x for x, _ in cs)} of {sum(n for _, n in cs)}':>10}")
        mc = [it for it in gone if it.get("kind") != "hop1" and it["state_1"] == "named"]
        out.append("main comparison (first hop entity-level), removed by second-hop state: " +
                   ", ".join(f"{NAME[s]} {sum(it['state_2'] == s for it in mc)}" for s, _ in ST))
    out.append("\n=== 3. Passage length on the cleaned main questions, by the state of the passage's hop")
    out.append(f"{'passage':<28}{'state':<16}{'n':>6}{'chars mean':>12}{'median':>8}{'words mean':>12}{'median':>8}{'at cap':>8}{'empty':>7}")
    for key, st, title in (("passage_1", "state_1", "passage 1 (page of A)"), ("passage_2", "state_2", "passage 2 (page of B)")):
        by = defaultdict(list)
        for it in main_q:
            by[it[st]].append(it.get(key) or "")
        for s, _ in ST:
            ps = by[s]
            if ps:
                ch = [len(p) for p in ps]
                wd = [len(p.split()) for p in ps]
                out.append(f"{title:<28}{NAME[s]:<16}{len(ps):>6}{mean(ch):>12.0f}{median(ch):>8.0f}{mean(wd):>12.0f}{median(wd):>8.0f}"
                           f"{100 * sum(x >= 1490 for x in ch) / len(ch):>7.0f}%{100 * sum(x == 0 for x in ch) / len(ch):>6.0f}%")
    out.append("second passage, main comparison only (first hop entity-level):")
    for s, _ in ST:
        ps = [it.get("passage_2") or "" for it in main_q if it["state_1"] == "named" and it["state_2"] == s]
        if ps:
            ch = [len(p) for p in ps]
            out.append(f"  {NAME[s]:<16}{len(ps):>6} questions, {mean(ch):.0f} characters on average (median {median(ch):.0f}), "
                       f"{mean(len(p.split()) for p in ps):.0f} words")
    text = "\n".join(out)
    print(text)
    open(a.out, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
