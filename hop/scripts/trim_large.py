#!/usr/bin/env python3
"""VAGUE-Large: balance the built items and split them into train, dev and test.

    python3 trim_large.py --items 'large/built/items_*.jsonl' --out large/final

The builder already caps every cell (1,000 without an absent hop, 400 with one, 400 first-hop items per state), keeps
at most --per-bridge items per bridge and one item per source entity in a cell, and leaves out every bridge and chain
of VAGUE-Eval. This script then applies the rules that keep larger cells balanced:
  1. chain types: in a domain with at least 7 relation pairs, no pair fills more than 15% of a cell;
  2. the main comparison: within a domain, the entity-level / entity-level cell and the entity-level / category-level
     cell are trimmed to at most 1.5 times the smaller of the two;
  3. domains: no domain holds more than 40% of the main items (trimmed evenly across its cells).
Every item then gets a split (80% train, 10% dev, 10% test) decided by its bridge, so one bridge never sits in two
splits. Writes one items file per domain and kind, and large_summary.txt. Standard library only.
"""
import argparse
import glob
import hashlib
import json
import os
import random
from collections import Counter, defaultdict

AB = {"named": "E", "family": "C", "silent": "A"}


def cell(it):
    return f'{AB[it["state_1"]]}/{AB[it["state_2"]]}' if it.get("kind") != "hop1" else f'first hop {AB[it["state_1"]]}'


def split_of(bridge):
    h = int(hashlib.sha1(bridge.encode("utf-8")).hexdigest(), 16) % 100
    return "train" if h < 80 else ("dev" if h < 90 else "test")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--type-share", type=float, default=0.15)
    ap.add_argument("--min-types", type=int, default=7)
    ap.add_argument("--pair-ratio", type=float, default=1.5)
    ap.add_argument("--domain-share", type=float, default=0.40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    items = [json.loads(l) for p in sorted({f for x in a.items for f in glob.glob(x)}) for l in open(p, encoding="utf-8")]
    if not items:
        raise SystemExit("no items found")
    before = Counter((it["graph"], cell(it)) for it in items)
    by = defaultdict(list)
    for it in items:
        by[(it["graph"], cell(it))].append(it)
    for v in by.values():
        rng.shuffle(v)
    log = []

    # 1. chain types
    pairs_in = defaultdict(set)
    for it in items:
        pairs_in[it["graph"]].add(it["pair"])
    for (g, c), v in list(by.items()):
        if len(pairs_in[g]) < a.min_types:
            continue
        cap = max(1, int(a.type_share * len(v)))
        n, kept = Counter(), []
        for it in v:
            if n[it["pair"]] < cap:
                kept.append(it)
                n[it["pair"]] += 1
        if len(kept) < len(v):
            log.append(f"{g} {c}: {len(v) - len(kept)} items over the {int(100 * a.type_share)}% share of one chain type")
        by[(g, c)] = kept

    # 2. the main comparison, entity-level against category-level second hop
    for g in {g for g, _c in by}:
        ee, ec = by.get((g, "E/E"), []), by.get((g, "E/C"), [])
        if not ee or not ec:
            continue
        lim = int(a.pair_ratio * min(len(ee), len(ec)))
        for c in ("E/E", "E/C"):
            if len(by[(g, c)]) > lim:
                log.append(f"{g} {c}: trimmed from {len(by[(g, c)])} to {lim} (at most {a.pair_ratio} times its partner)")
                by[(g, c)] = by[(g, c)][:lim]

    # 3. domains
    main_n = lambda g: sum(len(v) for (gg, c), v in by.items() if gg == g and not c.startswith("first"))  # noqa: E731
    total = sum(main_n(g) for g in {g for g, _c in by})
    for g in sorted({g for g, _c in by}):
        n = main_n(g)
        others = total - n
        cap = int(a.domain_share / (1 - a.domain_share) * others)
        if others and n > cap:
            f = cap / n
            for (gg, c) in list(by):
                if gg == g and not c.startswith("first"):
                    by[(gg, c)] = by[(gg, c)][:max(1, int(len(by[(gg, c)]) * f))]
            log.append(f"{g}: main items trimmed by {100 * (1 - f):.0f}% to keep the domain at {int(100 * a.domain_share)}% of Large")
            total = total - n + main_n(g)

    os.makedirs(a.out, exist_ok=True)
    out = defaultdict(list)
    for (g, c), v in by.items():
        for it in v:
            it["split"] = split_of(it["b"])
            it["tier"] = "large"
            out[(g, "hop1" if c.startswith("first") else "main")].append(it)
    for (g, k), v in out.items():
        v.sort(key=lambda it: it["id"])
        name = f"items_{g}.jsonl" if k == "main" else f"items_hop1_{g}.jsonl"
        with open(os.path.join(a.out, name), "w", encoding="utf-8") as fh:
            for it in v:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")

    after = Counter()
    for (g, c), v in by.items():
        after[(g, c)] = len(v)
    cells = ["E/E", "E/C", "E/A", "C/E", "C/C", "C/A", "A/E", "A/C", "A/A", "first hop E", "first hop C", "first hop A"]
    graphs = sorted({g for g, _c in before})
    lines = ["# VAGUE-Large: items per domain and cell (built -> kept)", f"{'cell':<14}" + "".join(f"{g:>20}" for g in graphs)]
    for c in cells:
        lines.append(f"{c:<14}" + "".join(f"{str(before[(g, c)]) + ' -> ' + str(after[(g, c)]):>20}" for g in graphs))
    lines.append(f"{'total':<14}" + "".join(f"{sum(after[(g, c)] for c in cells):>20,}" for g in graphs))
    sp = Counter(it["split"] for v in out.values() for it in v)
    n_all = sum(sp.values())
    lines.append(f"\n{n_all:,} items: " + ", ".join(f"{k} {sp[k]:,}" for k in ("train", "dev", "test")))
    disj = sum(1 for v in out.values() for it in v if not it.get("shares_eval_bridge"))
    lines.append(f"{disj:,} of them share no bridge with Eval (shares_eval_bridge false)")
    lines += ["", "trimming:"] + (["  " + x for x in log] or ["  none"])
    text = "\n".join(lines)
    print(text)
    open(os.path.join(a.out, "large_summary.txt"), "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
