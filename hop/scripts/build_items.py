#!/usr/bin/env python3
"""Turn census chains into pilot items: a question, six options, two passages, and the labels.

    python3 build_items.py --graph primekg --work work/primekg --census results/primekg \\
        --wiki-cache cache/wiki --names-cache cache/names --out pilot/items_primekg.jsonl

Chains come from census_chains.csv (buildable ones only). Per cell of the grid it takes --per-key items for the
four cells without a silent hop and --per-silent for the five with one, spread over relation pairs, with at most
--per-bridge items per bridge. A family state is used only where the census found it at --min-lift times its
chance rate for that pair and hop.

Each passage is cut from the cleaned page: the opening plus a window around every mention of the target or its
family. The state is then measured again on the passage itself, and the item is dropped if it differs, so the
label describes exactly the text a model reads.

Options are C, four sibling distractors (never a valid answer), and "Not enough information to tell".
Needs the caches the census filled; fetches nothing. Standard library only.
"""
import argparse
import csv
import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import name_tiers as nt  # noqa: E402
import chain_census as cc  # noqa: E402
from cleantext import snippet  # noqa: E402
from graphs import QUESTIONS  # noqa: E402

NEI = "Not enough information to tell"
KEY = [(a, b) for a in ("named", "family") for b in ("named", "family")]


def outcome(s1, s2):
    if "silent" in (s1, s2):
        return "unanswerable"
    return "answerable" if (s1, s2) == ("named", "named") else "resolvable"


def passage_state(text, sets):
    low = text.lower()
    for k, s in enumerate(sets):
        for p in s:
            if len(p.strip()) >= 4 and p.split()[0].lower() in low and nt.mentions(text, p):
                return cc.state_of(k)
    return "silent"


def excluded(patterns):
    """Bridges and (A, B, C) chains of the items in these files (main and first-hop items)."""
    import glob
    bridges, chains = set(), set()
    for p in sorted({f for pat in patterns for f in glob.glob(pat)}):
        for line in open(p, encoding="utf-8"):
            it = json.loads(line)
            if it.get("b"):
                bridges.add(it["b"])
            if it.get("a") and it.get("b") and it.get("c"):
                chains.add((it["a"], it["b"], it["c"]))
    if patterns:
        print(f"  excluding {len(bridges):,} bridges and {len(chains):,} chains used in {', '.join(patterns)}")
    return bridges, chains


def question_for(pair_label, a_name):
    r1, r2 = pair_label.split(" -> ")
    if (r1, r2) in QUESTIONS:
        return QUESTIONS[(r1, r2)].format(a=a_name)
    if "|" in r1:                                    # Wikidata: the chain id is the part before the bar
        from wikidata_chains import CHAINS
        from wikidata_chains_ext import ALL_CHAINS
        q = {c[0]: c[8] for c in CHAINS + ALL_CHAINS}.get(r1.split("|")[0])
        if q:
            return q.format(a=a_name)
    return f"{a_name} is linked to an entity by '{r1}'. Which of these is linked to that entity by '{r2}'?"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--census", required=True, help="folder with census_chains.csv and census_edges.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--wiki-cache", default="cache/wiki")
    ap.add_argument("--names-cache", default="cache/names")
    ap.add_argument("--pairs", default="", help='use only these relation pairs, e.g. "feedsOn -> feedsOn"; comma separated')
    ap.add_argument("--per-key", type=int, default=15)
    ap.add_argument("--per-silent", type=int, default=8)
    ap.add_argument("--per-bridge", type=int, default=2)
    ap.add_argument("--min-lift", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="items files (globs) whose bridges and chains must not be reused: VAGUE-Large leaves out Eval's")
    ap.add_argument("--exclude-mode", choices=["bridge", "chain"], default="bridge",
                    help="bridge: leave out every bridge of the excluded items; chain: leave out only their exact chains, and "
                         "mark items that share a bridge with them (shares_eval_bridge)")
    ap.add_argument("--id-prefix", default="", help='prefix for item ids, e.g. "L-" for VAGUE-Large')
    ap.add_argument("--role-distractors", action="store_true",
                    help="distractors must be targets of the second relation (same role as the answer), and on items whose "
                         "second hop is family only, members of the named family. For graphs whose types mix roles "
                         "(Wikidata: a 'place' may be a town or a stadium)")
    a = ap.parse_args()
    spec = cc.load_spec(a.graph, a.work)
    if spec.get("binomials"):
        os.environ["NT_ABBREV_BINOMIALS"] = "1"
    G = cc.Graph(a.work, spec)
    names = cc.Names(G, a.names_cache)
    rng = random.Random(a.seed)

    # where is a family state trustworthy? (pair, hop) -> family rate at least min-lift times chance
    obs, ch, n = Counter(), Counter(), Counter()
    fam_of = {}
    with open(os.path.join(a.census, "census_edges.csv"), newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            k = (r["pair"], r["hop"])
            n[k] += 1
            obs[k] += r["state"] == "family"
            ch[k] += r["floor_tier"] == "3"
            fam_of[(r["pair"], r["hop"], r["source"], r["target"])] = r["family"]
    trusted = {k for k in n if obs[k] / n[k] >= a.min_lift * max(ch[k] / n[k], 0.002)}

    only = {p.strip() for p in a.pairs.split(",") if p.strip()}
    ex_b, ex_chain = excluded(a.exclude)
    dropped = Counter()
    by_cell = defaultdict(list)
    with open(os.path.join(a.census, "census_chains.csv"), newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["buildable"] != "1" or (only and r["pair"] not in only):
                continue
            if (r["state_1"] == "family" and (r["pair"], "1") not in trusted) or \
               (r["state_2"] == "family" and (r["pair"], "2") not in trusted):
                continue
            if (a.exclude_mode == "bridge" and r["b"] in ex_b) or (r["a"], r["b"], r["c"]) in ex_chain:
                dropped["bridge or chain used in the excluded items"] += 1
                continue
            by_cell[(r["state_1"], r["state_2"])].append(r)

    items = []
    for s1 in cc.STATES:
        for s2 in cc.STATES:
            cell = (s1, s2)
            want = a.per_key if cell in KEY else a.per_silent
            rows = by_cell.get(cell, [])
            rng.shuffle(rows)
            by_pair = defaultdict(list)                 # round-robin over relation pairs
            for r in rows:
                by_pair[r["pair"]].append(r)
            order, queues = [], [by_pair[p] for p in sorted(by_pair)]
            while any(queues):
                for q in queues:
                    if q:
                        order.append(q.pop())
            used_b, used_a, got = Counter(), set(), 0
            for r in order:
                if got >= want:
                    break
                if used_b[r["b"]] >= a.per_bridge or r["a"] in used_a:
                    continue
                it = build(G, names, a, r, rng, fam_of, dropped)
                if it:
                    it["id"] = f"{a.id_prefix}{a.graph}-{len(items):04d}"
                    if a.exclude:
                        it["shares_eval_bridge"] = it["b"] in ex_b
                    items.append(it)
                    used_b[r["b"]] += 1
                    used_a.add(r["a"])
                    got += 1
            print(f"  {s1:>6} / {s2:<6}  wanted {want:>3}  built {got:>3}  (from {len(rows):,} candidate chains)")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"wrote {len(items)} items to {a.out}; outcomes {dict(Counter(i['outcome'] for i in items))}"
          + (f"; dropped {dict(dropped)}" if dropped else ""))


def build(G, names, a, r, rng, fam_of, dropped):
    r1, r2 = r["pair"].split(" -> ")
    tb, tc = G.tgt_type(r1), G.tgt_type(r2)
    A, B, C = r["a"], r["b"], r["c"]
    raw_a, raw_b = nt.read_article(a.wiki_cache, A), nt.read_article(a.wiki_cache, B)
    if not raw_a or not raw_b:
        dropped["page not in cache"] += 1
        return None
    sets_b, _ = names.sets(B, tb)
    sets_c, _ = names.sets(C, tc)
    p1 = snippet(raw_a, sets_b[3], lead=600, cap=1500)
    p2 = snippet(raw_b, sets_c[3], lead=600, cap=1500)
    if passage_state(p1, sets_b) != r["state_1"] or passage_state(p2, sets_c) != r["state_2"]:
        dropped["passage state differs from page state"] += 1
        return None
    valid = G.valid_answers(A, r1, r2)
    bad = {v.lower() for v in valid} | {A.lower(), B.lower()}
    f2 = fam_of.get((r["pair"], "2", B, C), "")
    if a.role_distractors:
        role = G.inn[r2]
        if r["state_2"] == "family" and f2:          # the passage names this family: every option must belong to it
            dist = sorted(x for x in G.candidates(f2, tc, r2) if x.lower() not in bad)
        else:
            dist = [x for x in G.distractors(C, tc, bad, G.lineage(C, tc), k=40) if x in role]
    else:
        dist = G.distractors(C, tc, bad, G.lineage(C, tc))
    if len(dist) < 4:
        dropped["fewer than four distractors"] += 1
        return None
    # a distractor must not be named in either passage, or the passage would point at a wrong option
    dist = [d for d in dist if passage_state(p1 + " " + p2, [names.sets(d, tc)[0][2]] * 3) == "silent"]
    if len(dist) < 4:
        dropped["distractors appear in the passages"] += 1
        return None
    opts = rng.sample(dist, 4) + [C]
    rng.shuffle(opts)
    opts.append(NEI)
    f1 = fam_of.get((r["pair"], "1", A, B), "")
    return {"graph": a.graph, "pair": r["pair"], "a": A, "b": B, "c": C, "question": question_for(r["pair"], A),
            "options": opts, "answer": "ABCDEF"[opts.index(C)], "nei": "F",
            "passage_1": p1, "passage_2": p2, "state_1": r["state_1"], "state_2": r["state_2"],
            "outcome": outcome(r["state_1"], r["state_2"]), "family_1": f1, "family_2": f2,
            "candidates_1": sorted(G.candidates(f1, tb, r1) | {B})[:64] if f1 else [],
            "candidates_2": sorted(G.candidates(f2, tc, r2) | {C})[:64] if f2 else [],
            "reverse_1": r["reverse_1"], "reverse_2": r["reverse_2"], "valid_answers": sorted(valid)[:200]}


if __name__ == "__main__":
    main()
