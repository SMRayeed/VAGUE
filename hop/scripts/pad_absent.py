#!/usr/bin/env python3
"""Length-matched absent passages: the control for "absent passages are half as long".

    python3 pad_absent.py --items 'eval4/option_check/items_clean/*.jsonl' --wiki-caches cache/wiki /main/cache/wiki \\
        --work-roots work /main/work --names-cache cache/names --out eval4/length_control

An absent second passage is the opening of the bridge's article (600 characters), because no mention adds a window. This
script lengthens it to the length of the other passages (--target, 1,300 characters) with further windows from the same
article, in the same format ("... window ..."). A window is used only if it contains no option of the question, no word
of the answer's name, and no word of the category names recorded for the question; where the domain's graph and name
cache load, the padded passage is also checked with the pipeline's own rule and must still come out as absent.
Only main questions with an absent second hop are written; ids are unchanged, so the answers line up with the main run.
The reverse control is written too: category-level second passages cut down to the length of an absent one (--short,
600 characters): the opening of the article and one window around the mention of the category, so the passage still
names the category. Questions whose category mention cannot be located in the passage are left out.
Writes items_pad.jsonl and items_trim.jsonl (run each with: pilot_local.py --conds p12) and pad_report.txt.
Standard library only.
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict
from statistics import mean, median

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cleantext import clean_wikitext  # noqa: E402
import name_tiers as nt  # noqa: E402

STOP = set("the a an of and or in on to for with by from at as is are was were be been its their this that these those into "
           "other type form disease syndrome process pathway regulation positive negative response activity cell cells "
           "species award best not enough information tell".split())


def words(s):
    return {w for w in re.findall(r"[a-z0-9]+", (s or "").lower()) if len(w) >= 4 and w not in STOP}


def chunks(text, start, size):
    """Windows of about `size` characters after `start`, cut at sentence ends where one is near."""
    out, i, n = [], start, len(text)
    while i < n - 80:
        j = min(n, i + size)
        k = max(text.rfind(". ", i + size // 2, j), text.rfind("\n", i + size // 2, j))
        j = k + 1 if k > 0 and j < n else j
        c = text[i:j].strip()
        if len(c) >= 80:
            out.append(c)
        i = j
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--wiki-caches", nargs="+", required=True)
    ap.add_argument("--work-roots", nargs="*", default=[])
    ap.add_argument("--names-cache", default="")
    ap.add_argument("--target", type=int, default=1300)
    ap.add_argument("--cap", type=int, default=1500)
    ap.add_argument("--lead", type=int, default=600)
    ap.add_argument("--win", type=int, default=560)
    ap.add_argument("--short", type=int, default=600)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items, cats = [], []
    for p in sorted({f for x in a.items for f in glob.glob(x)}):
        for l in open(p, encoding="utf-8"):
            if l.strip():
                it = json.loads(l)
                if it.get("kind") != "hop1" and it["state_2"] == "silent":
                    items.append(it)
                elif it.get("kind") != "hop1" and it["state_2"] == "family":
                    cats.append(it)
    if not items:
        raise SystemExit("no main question with an absent second hop found")
    print(f"{len(items)} absent and {len(cats)} category-level second hops", flush=True)
    by_graph = defaultdict(list)
    for it in items:
        by_graph[it["graph"]].append(it)

    checker = {}                                          # graph -> function(item, passage) -> state, or None
    for g in sorted(set(by_graph) | {it["graph"] for it in cats}):
        checker[g] = None
        for root in a.work_roots:
            work = os.path.join(root, g)
            if not os.path.isdir(work) or not a.names_cache:
                continue
            try:
                import chain_census as cc
                from build_items import passage_state
                spec = cc.load_spec(g, work)
                if spec.get("binomials"):
                    os.environ["NT_ABBREV_BINOMIALS"] = "1"
                G = cc.Graph(work, spec)
                names = cc.Names(G, a.names_cache)

                def chk(it, text, G=G, names=names, passage_state=passage_state):
                    r2 = it["pair"].split(" -> ")[1]
                    sets_c, _ = names.sets(it["c"], G.tgt_type(r2))
                    return passage_state(text, sets_c)
                probe = (by_graph.get(g) or [it for it in cats if it["graph"] == g])[0]
                chk(probe, probe["passage_2"])
                checker[g] = chk
                print(f"{g}: the pipeline's state rule is loaded from {work}", flush=True)
                break
            except Exception as e:                        # noqa: BLE001
                print(f"{g}: could not load the pipeline's state rule from {work} ({type(e).__name__}: {e}); "
                      f"the word check alone is used", flush=True)
    out_items, rep, why = [], defaultdict(list), Counter()
    for it in items:
        g = it["graph"]
        raw = next((t for t in (nt.read_article(c, it["b"]) for c in a.wiki_caches) if t), None)
        base = it["passage_2"] or ""
        if not raw:
            why[(g, "article not in a cache")] += 1
            continue
        text = clean_wikitext(raw)
        ban = words(it["c"]) | words(it.get("family_2")) | words(it.get("family_1"))
        opts = [re.sub(r"\s+", " ", o).strip().lower() for o in it["options"][:-1]]
        start = a.lead
        if base[:40] and text.find(base[:40].strip()) > 0:        # the passage does not open the article: start after it
            start = text.find(base[:40].strip()) + a.lead
        padded, used, rejected = base.rstrip(), 0, 0
        for c in chunks(text, start, a.win):
            if len(padded) >= a.target:
                break
            low = re.sub(r"\s+", " ", c).lower()
            if c[:60] in base or any(o in low for o in opts) or (ban & words(c)):
                rejected += 1
                continue
            cand = padded + "\n... " + c
            cand = (cand[:min(a.cap, a.target + 40) - 4].rstrip() + " ...")
            if checker[g] and checker[g](it, cand) != "silent":
                rejected += 1
                continue
            padded, used = cand, used + 1
        if checker[g] and checker[g](it, padded) != "silent":
            why[(g, "the passage itself is not absent under the rule")] += 1
            continue
        if len(padded) < 0.75 * a.target:
            why[(g, "article too short or nothing usable to add")] += 1
            continue
        new = dict(it)
        new["passage_2"] = padded
        new["pad"] = {"from": len(base), "to": len(padded), "windows": used, "rejected": rejected}
        for k in ("rag", "rag_dense", "rag_iter", "agent", "robust", "resolve", "pool", "open_correct"):   # ask p12 only
            new.pop(k, None)
        out_items.append(new)
        rep[g].append((len(base), len(padded), used))
    # ---- the reverse control: category-level passages cut to the length of an absent one
    trims, trep, twhy = [], defaultdict(list), Counter()
    for it in cats:
        g, p2, fam = it["graph"], it["passage_2"] or "", (it.get("family_2") or "").strip()
        m = None
        if len(fam) >= 4:
            m = re.search(r"(?<![a-z0-9])" + r"\s+".join(re.escape(w) for w in fam.lower().split()) + r"(?:e?s)?(?![a-z0-9])", p2.lower())
        if not m:
            twhy[(g, "category name not found in the passage as written")] += 1
            continue
        if m.end() <= a.short - 20:
            short = p2[:a.short].rstrip()
        else:
            half = max(60, (a.short - 320) // 2)
            lo, hi = max(300, m.start() - half), min(len(p2), m.end() + half)
            short = p2[:300].rstrip() + "\n... " + p2[lo:hi].strip() + " ..."
        if fam.lower() not in short.lower() or (checker.get(g) and checker[g](it, short) != "family"):
            twhy[(g, "the cut passage is not category-level under the rule")] += 1
            continue
        new = dict(it)
        new["passage_2"] = short
        new["trim"] = {"from": len(p2), "to": len(short)}
        for k in ("rag", "rag_dense", "rag_iter", "agent", "robust", "resolve", "pool", "open_correct"):
            new.pop(k, None)
        trims.append(new)
        trep[g].append((len(p2), len(short)))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "items_trim.jsonl"), "w", encoding="utf-8") as fh:
        for it in trims:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    with open(os.path.join(a.out, "items_pad.jsonl"), "w", encoding="utf-8") as fh:
        for it in out_items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    lines = [f"Length-matched absent passages: {len(out_items)} of {len(items)} main questions with an absent second hop.",
             f"{'domain':<12}{'questions':>10}{'padded':>8}{'chars before':>14}{'after (mean)':>14}{'median':>8}{'windows':>9}{'state rule':>14}"]
    for g in sorted(by_graph):
        r = rep[g]
        lines.append(f"{g:<12}{len(by_graph[g]):>10}{len(r):>8}" + (f"{mean(x for x, _, _ in r):>14.0f}{mean(y for _, y, _ in r):>14.0f}"
                     f"{median(y for _, y, _ in r):>8.0f}{mean(z for _, _, z in r):>9.1f}" if r else f"{'--':>14}{'--':>14}{'--':>8}{'--':>9}")
                     + f"{('pipeline' if checker[g] else 'words only'):>14}")
    cell = Counter(it["state_1"] for it in out_items)
    lines.append("by first-hop state: " + ", ".join(f"{k} {v}" for k, v in sorted(cell.items())))
    for (g, w), n in sorted(why.items()):
        lines.append(f"left out, {g}: {w}: {n}")
    lines.append("")
    lines.append(f"Category-level passages cut to the length of an absent one: {len(trims)} of {len(cats)} main questions with a category-level second hop.")
    lines.append(f"{'domain':<12}{'questions':>10}{'cut':>8}{'chars before':>14}{'after (mean)':>14}")
    for g in sorted({it["graph"] for it in cats}):
        r = trep[g]
        lines.append(f"{g:<12}{sum(it['graph'] == g for it in cats):>10}{len(r):>8}" + (f"{mean(x for x, _ in r):>14.0f}{mean(y for _, y in r):>14.0f}" if r else f"{'--':>14}{'--':>14}"))
    lines.append("by first-hop state: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(it["state_1"] for it in trims).items())))
    for (g, w), n in sorted(twhy.items()):
        lines.append(f"left out, {g}: {w}: {n}")
    text = "\n".join(lines)
    print(text)
    open(os.path.join(a.out, "pad_report.txt"), "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
