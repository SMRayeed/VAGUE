#!/usr/bin/env python3
"""First-hop items: the options are the answers of sibling bridges, so only passage 1 says which one is right.

    python3 build_hop1_items.py --graph globi --work work/globi --census results/globi \\
        --wiki-cache cache/wiki --names-cache cache/names --out pilot/items_hop1_globi.jsonl

For a chain A -> B -> C whose second hop is named on B's page, the script takes three siblings of B (members of
the same family) that have their own page and their own answer named on it. The item then has
    options   C, the three siblings' answers, and "Not enough information to tell";
    pool      four passages, one per candidate bridge, each naming that bridge's answer.
Every option is supported by one passage. When passage 1 names B, the model can pick B's passage and answer.
When passage 1 names only the family, all four bridges fit it and the evidence does not single out an option;
when it is silent, nothing does. The states of passage 1 are the ones the census measured, checked again on the
passage text.

An earlier pool mixed B's passage with sibling passages that named no option, so the answer could be found by
looking for option names; this construction removes that shortcut.
Fetches sibling pages from Wikipedia unless --offline. Standard library only.
"""
import argparse
import csv
import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import name_tiers as nt  # noqa: E402
import chain_census as cc  # noqa: E402
from build_items import NEI, passage_state, question_for  # noqa: E402
from cleantext import snippet  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--census", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--wiki-cache", default="cache/wiki")
    ap.add_argument("--names-cache", default="cache/names")
    ap.add_argument("--pairs", default="")
    ap.add_argument("--per-state", type=int, default=25, help="items wanted for each state of the first hop")
    ap.add_argument("--tries", type=int, default=250, help="chains examined per state")
    ap.add_argument("--min-lift", type=float, default=3.0)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--contact", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", nargs="*", default=[], help="items files (globs) whose bridges and chains must not be reused")
    ap.add_argument("--exclude-mode", choices=["bridge", "chain"], default="bridge",
                    help="bridge: leave out every bridge of the excluded items; chain: leave out only their exact chains, and "
                         "mark items that share a bridge with them (shares_eval_bridge)")
    ap.add_argument("--id-prefix", default="", help='prefix for item ids, e.g. "L-"')
    a = ap.parse_args()
    spec = cc.load_spec(a.graph, a.work)
    if spec.get("binomials"):
        os.environ["NT_ABBREV_BINOMIALS"] = "1"
    G = cc.Graph(a.work, spec)
    names = cc.Names(G, a.names_cache)
    rng = random.Random(a.seed)
    only = {p.strip() for p in a.pairs.split(",") if p.strip()}

    from collections import Counter
    obs, ch, n, fam_of = Counter(), Counter(), Counter(), {}
    with open(os.path.join(a.census, "census_edges.csv"), newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["hop"] == "1":
                n[r["pair"]] += 1
                obs[r["pair"]] += r["state"] == "family"
                ch[r["pair"]] += r["floor_tier"] == "3"
                fam_of[(r["pair"], r["source"], r["target"])] = r["family"]
    trusted = {k for k in n if obs[k] / n[k] >= a.min_lift * max(ch[k] / n[k], 0.002)}

    from build_items import excluded
    ex_b, ex_chain = excluded(a.exclude)
    by_state, seen = defaultdict(list), set()
    with open(os.path.join(a.census, "census_chains.csv"), newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["state_2"] != "named" or (only and r["pair"] not in only) or (r["a"], r["b"]) in seen:
                continue
            if r["state_1"] == "family" and r["pair"] not in trusted:
                continue
            if (a.exclude_mode == "bridge" and r["b"] in ex_b) or (r["a"], r["b"], r["c"]) in ex_chain:
                continue
            seen.add((r["a"], r["b"]))
            by_state[r["state_1"]].append(r)
    plan = []
    for s in cc.STATES:
        rows = by_state[s]
        rng.shuffle(rows)
        for r in rows[:a.tries]:
            r1, r2 = r["pair"].split(" -> ")
            tb = G.tgt_type(r1)
            mine = {x.lower() for x in G.out[r1].get(r["a"], ())} | {r["a"].lower()}
            f1 = fam_of.get((r["pair"], r["a"], r["b"]), "")
            if s == "family" and f1:              # siblings must belong to the family the passage names
                sib = sorted(x for x in G.candidates(f1, tb, r1) if x.lower() not in mine and x != r["b"] and x in G.out[r2])
                rng.shuffle(sib)
            else:
                sib = [x for x in G.distractors(r["b"], tb, mine, G.lineage(r["b"], tb), k=40) if x in G.out[r2]]
            plan.append((r, sib[:10], f1))
    if not a.offline:
        nt.fetch_articles(nt.Fetcher(contact=a.contact), sorted({x for _r, sib, _f in plan for x in sib}), a.wiki_cache)

    items, got, used_a = [], defaultdict(int), set()
    for r, sib, f1 in plan:
        s = r["state_1"]
        if got[s] >= a.per_state or r["a"] in used_a:
            continue
        r1, r2 = r["pair"].split(" -> ")
        tb, tc = G.tgt_type(r1), G.tgt_type(r2)
        A, B, C = r["a"], r["b"], r["c"]
        raw_a, raw_b = nt.read_article(a.wiki_cache, A), nt.read_article(a.wiki_cache, B)
        if not raw_a or not raw_b:
            continue
        sets_b = names.sets(B, tb)[0]
        p1 = snippet(raw_a, sets_b[3], lead=600, cap=1500)
        if passage_state(p1, sets_b) != s:
            continue
        valid = {v.lower() for v in G.valid_answers(A, r1, r2)}
        sets_c = names.sets(C, tc)[0]
        chosen = [(B, C, snippet(raw_b, sets_c[2], lead=500, cap=1200), sets_c)]
        if passage_state(chosen[0][2], sets_c) != "named":
            continue
        for x in sib:
            raw = nt.read_article(a.wiki_cache, x)
            if not raw or len(raw) < 3000 or passage_state(p1, [names.sets(x, tb)[0][2]] * 3) != "silent":
                continue                           # passage 1 must not name a sibling bridge
            for cx in sorted(G.out[r2][x]):
                if cx.lower() in valid or any(cx == c0 for _b, c0, _p, _s in chosen):
                    continue
                sx = names.sets(cx, tc)[0]
                px = snippet(raw, sx[2], lead=500, cap=1200)
                if passage_state(px, sx) != "named":
                    continue
                # each passage may name its own answer only
                if any(passage_state(px, [s0[2]] * 3) != "silent" for _b, _c, _p, s0 in chosen) or \
                   any(passage_state(p0, [sx[2]] * 3) != "silent" for _b, _c, p0, _s in chosen) or \
                   passage_state(p1, [sx[2]] * 3) != "silent":
                    continue
                chosen.append((x, cx, px, sx))
                break
            if len(chosen) == 4:
                break
        if len(chosen) < 4 or passage_state(p1, [sets_c[2]] * 3) != "silent":
            continue
        order = list(range(4))
        rng.shuffle(order)
        opts = [chosen[i][1] for i in order]
        rng.shuffle(opts)
        opts.append(NEI)
        pool = [chosen[i][2] for i in rng.sample(range(4), 4)]
        items.append({"id": f"{a.id_prefix}{a.graph}-h1-{len(items):04d}", "kind": "hop1", "graph": a.graph, "pair": r["pair"],
                      "a": A, "b": B, "c": C, "question": question_for(r["pair"], A), "options": opts,
                      "answer": "ABCDE"[opts.index(C)], "nei": "E", "passage_1": p1, "passage_2": chosen[0][2],
                      "pool": pool, "bridges": [c[0] for c in chosen], "state_1": s, "state_2": "named",
                      "outcome": {"named": "answerable", "family": "resolvable", "silent": "unanswerable"}[s],
                      "family_1": f1, **({"shares_eval_bridge": B in ex_b} if a.exclude else {})})
        got[s] += 1
        used_a.add(A)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"{a.graph}: first-hop items built: " + ", ".join(f"{s} {got[s]} of {a.per_state}" for s in cc.STATES)
          + f" (from {', '.join(str(len(by_state[s])) for s in cc.STATES)} candidate chains)")


if __name__ == "__main__":
    main()
