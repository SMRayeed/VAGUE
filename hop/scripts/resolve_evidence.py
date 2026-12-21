#!/usr/bin/env python3
"""Add the evidence a resolve step could find to each resolvable pilot item.

    python3 resolve_evidence.py --graph globi --work work/globi --items pilot/items_globi.jsonl \\
        --wiki-cache cache/wiki --names-cache cache/names

For a hop whose passage names only the family, the ontology gives a candidate list. This script opens each
candidate's own Wikipedia page and keeps the sentences that mention the other end of the hop:
    hop 1 family only: pages of the candidate bridges, where they mention A;
    hop 2 family only: pages of the five answer options, where they mention the bridge B.
The passages are stored in the item as `resolve` (text), with `resolve_n` (how many candidates had one) and
`resolve_gold` (1 when the true entity is among them). Item ids and all other fields stay as they are, so
answers already collected remain valid. Fetches candidate pages from Wikipedia unless --offline.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import name_tiers as nt  # noqa: E402
import chain_census as cc  # noqa: E402
from build_items import passage_state  # noqa: E402
from cleantext import snippet  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--wiki-cache", default="cache/wiki")
    ap.add_argument("--names-cache", default="cache/names")
    ap.add_argument("--max-passages", type=int, default=6)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--no-pool", action="store_true", help="skip the passage pool on main items (the first-hop items replaced it)")
    ap.add_argument("--contact", default="")
    a = ap.parse_args()
    spec = cc.load_spec(a.graph, a.work)
    if spec.get("binomials"):
        os.environ["NT_ABBREV_BINOMIALS"] = "1"
    G = cc.Graph(a.work, spec)
    names = cc.Names(G, a.names_cache)
    items = [json.loads(l) for l in open(a.items, encoding="utf-8")]
    jobs = []                                   # (item, hop, candidates, entity to look for, its type, gold)
    for it in items:
        if it["outcome"] != "resolvable":
            continue
        r1, r2 = it["pair"].split(" -> ")
        if it["state_1"] == "family":
            jobs.append((it, 1, it["candidates_1"] or [it["b"]], it["a"], G.src_type(r1), it["b"]))
        if it["state_2"] == "family":
            jobs.append((it, 2, [o for o in it["options"][:5]], it["b"], G.tgt_type(r1), it["c"]))
    pages = sorted({c for _it, _h, cands, _e, _t, _g in jobs for c in cands})
    if not a.offline:
        nt.fetch_articles(nt.Fetcher(contact=a.contact), pages, a.wiki_cache)
    found = {}
    for it, hop, cands, ent, typ, gold in jobs:
        sets = names.sets(ent, typ)[0]
        own = sets[2]
        out = found.setdefault(it["id"], {"text": [], "gold": 0})
        for c in cands:
            raw = nt.read_article(a.wiki_cache, c)
            if not raw:
                continue
            p = snippet(raw, own, lead=0, win=220, cap=500)
            if p and passage_state(p, [own] * 3) == "named":
                if len(out["text"]) < a.max_passages or c == gold:
                    out["text"].append(f"From the page of {c}: {p.strip()}")
                out["gold"] |= int(c == gold)
    # The passage pool: B's passage among the passages of three sibling bridges. With both passages handed over,
    # the second one gives the bridge away; here the model has to work out from passage 1 which one to read.
    import random
    sib, n_pool = {}, 0
    for it in ([] if a.no_pool else items):
        r1, r2 = it["pair"].split(" -> ")
        tb = G.tgt_type(r1)
        bad = {x.lower() for x in G.out[r1].get(it["a"], ())} | {it["a"].lower()}
        sib[it["id"]] = G.distractors(it["b"], tb, bad, G.lineage(it["b"], tb), k=8)
    if not a.offline:
        nt.fetch_articles(nt.Fetcher(contact=a.contact), sorted({s for v in sib.values() for s in v}), a.wiki_cache)
    for it in ([] if a.no_pool else items):
        r1, r2 = it["pair"].split(" -> ")
        sets_c = names.sets(it["c"], G.tgt_type(r2))[0]
        others = []
        for s in sib[it["id"]]:
            raw = nt.read_article(a.wiki_cache, s)
            if raw and len(raw) >= 3000:
                p = snippet(raw, sets_c[3], lead=600, cap=1500)
                if passage_state(p, sets_c) == "silent":     # a sibling's page must not hand over the answer
                    others.append(p)
            if len(others) == 3:
                break
        it.pop("pool", None)
        if len(others) == 3:
            pool = others + [it["passage_2"]]
            random.Random(it["id"]).shuffle(pool)
            it["pool"] = pool
            n_pool += 1
    if not a.no_pool:
        print(f"{a.graph}: passage pool built for {n_pool} of {len(items)} items")
    n = g = 0
    with open(a.items, "w", encoding="utf-8") as fh:
        for it in items:
            if it["outcome"] == "resolvable":
                f = found.get(it["id"], {"text": [], "gold": 0})
                it["resolve"] = "\n\n".join(f["text"])
                it["resolve_n"], it["resolve_gold"] = len(f["text"]), f["gold"]
                n += 1
                g += f["gold"]
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"{a.graph}: {n} resolvable items; a candidate page confirms the true entity in {g} "
          f"({100 * g / max(1, n):.0f}%); {len(pages):,} candidate pages looked up")


if __name__ == "__main__":
    main()
