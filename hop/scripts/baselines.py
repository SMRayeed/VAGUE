#!/usr/bin/env python3
"""Add three things to the pilot items, in place (ids and existing fields are kept):

    rag      what a standard retriever returns: the top --k chunks by BM25 for the question, over every page the
             domain's items touch (sources, bridges, sibling bridges);
    agent    what a lookup pipeline in the style of VAGUE-Page gathers, with no access to the labels:
               1. read the source's page; find the bridges it names, or the families it names;
               2. a family is expanded through the ontology, and a candidate is kept only if its own page
                  mentions the source;
               3. on each bridge's page, keep the sentences that mention an answer option; if none does, look on
                  the options' pages for the bridge;
    open_*   the names an open-ended answer is scored against: the answer and every other valid answer
             (correct), the answer's family (family-level), and the sibling options (wrong).

    python3 baselines.py --graph primekg --work work/primekg --items pilot/items_primekg.jsonl pilot/items_hop1_primekg.jsonl

Fetches candidate and option pages from Wikipedia unless --offline. Standard library only.
"""
import argparse
from array import array
import json
import math
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import name_tiers as nt  # noqa: E402
import chain_census as cc  # noqa: E402
from build_items import passage_state  # noqa: E402
from cleantext import clean_wikitext, snippet  # noqa: E402

WORD = re.compile(r"[a-z0-9]+")


def chunks_of(title, text, size=900):
    out, cur = [], ""
    for para in re.split(r"\n+|(?<=[.!?])\s+", text):       # paragraphs, then sentences, packed up to `size`
        if len(cur) + len(para) > size and cur:
            out.append(cur.strip())
            cur = ""
        cur += para + " "
    if cur.strip():
        out.append(cur.strip())
    return [f"{title}: {c}" for c in out if len(c) > 80]


class BM25:
    """BM25 over an inverted index. Words found in more than a fifth of the chunks are kept apart: a query first
    gathers the chunks that share one of its rarer words, then scores those chunks on all of its words. When
    fewer than k chunks share a rarer word, every chunk is scored."""
    def __init__(self, docs, k1=1.5, b=0.75, common=0.2):
        self.docs, self.k1, self.b = docs, k1, b
        n = len(docs)
        self.len = array("I")
        post = {}
        for i, d in enumerate(docs):
            tf = Counter(WORD.findall(d.lower()))
            self.len.append(sum(tf.values()))
            for w, c in tf.items():
                e = post.get(w)
                if e is None:
                    e = post[w] = (array("I"), array("H"))
                e[0].append(i)
                e[1].append(min(c, 65535))
        self.avg = sum(self.len) / max(1, n)
        self.idf = {w: math.log(1 + (n - len(e[0]) + 0.5) / (len(e[0]) + 0.5)) for w, e in post.items()}
        self.rare = {w: e for w, e in post.items() if len(e[0]) <= common * n}
        self.common = {w: dict(zip(e[0], e[1])) for w, e in post.items() if len(e[0]) > common * n}

    def _w(self, w, tf, i):
        return self.idf[w] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))

    def top(self, query, k, only=None):
        q = [w for w in WORD.findall(query.lower()) if w in self.idf]
        score = {}
        if only is not None:                          # a few chunks: count their words directly
            for i in only:
                tf = Counter(WORD.findall(self.docs[i].lower()))
                score[i] = sum(self._w(w, tf[w], i) for w in q if w in tf)
        else:
            for w in q:
                if w in self.rare:
                    for i, c in zip(*self.rare[w]):
                        score[i] = score.get(i, 0.0) + self._w(w, c, i)
            cq = [w for w in q if w in self.common]
            if len(score) < k:                        # too few share a rarer word: score every chunk
                for i in range(len(self.docs)):
                    score.setdefault(i, 0.0)
            for w in cq:
                tfs = self.common[w]
                for i in score:
                    c = tfs.get(i)
                    if c:
                        score[i] += self._w(w, c, i)
        return [self.docs[i] for s, i in sorted(((s, i) for i, s in score.items()), reverse=True)[:k] if s > 0]


def build_corpus(items, G, page, fetch=None):
    """The retrieval corpus: every page the items touch, plus sibling bridges, cut into chunks.
    Returns (chunks, the page each chunk comes from, sibling bridges per item, page titles)."""
    sibs = {}
    for it in items:
        r1, r2 = it["pair"].split(" -> ")
        tb = G.tgt_type(r1)
        mine = {x.lower() for x in G.out[r1].get(it["a"], ())} | {it["a"].lower()}
        sibs[it["id"]] = it.get("bridges", [])[1:] or G.distractors(it["b"], tb, mine, G.lineage(it["b"], tb), k=4)
    if fetch:
        fetch([s for v in sibs.values() for s in v])
    titles = sorted({t for it in items for t in [it["a"], it["b"]] + sibs[it["id"]]})
    docs, owner = [], []
    for t in titles:
        for c in chunks_of(t, page(t)):
            docs.append(c)
            owner.append(t)
    return docs, owner, sibs, titles


def mentioned(text, low, names):
    return [n for n in names if len(n) >= 5 and n.lower() in low and nt.mentions(text, n)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--wiki-cache", default="cache/wiki")
    ap.add_argument("--names-cache", default="cache/names")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max-candidates", type=int, default=30)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--contact", default="")
    a = ap.parse_args()
    spec = cc.load_spec(a.graph, a.work)
    if spec.get("binomials"):
        os.environ["NT_ABBREV_BINOMIALS"] = "1"
    G = cc.Graph(a.work, spec)
    names = cc.Names(G, a.names_cache)
    fx = None if a.offline else nt.Fetcher(contact=a.contact)
    files = [p for p in a.items if os.path.exists(p)]
    data = {p: [json.loads(l) for l in open(p, encoding="utf-8")] for p in files}
    items = [it for p in files for it in data[p]]
    cleaned = {}

    def page(title):
        if title not in cleaned:
            raw = nt.read_article(a.wiki_cache, title)
            cleaned[title] = clean_wikitext(raw) if raw else ""
        return cleaned[title]

    def fetch(titles):
        if fx:
            nt.fetch_articles(fx, sorted(set(titles)), a.wiki_cache)
            for t in titles:
                cleaned.pop(t, None)

    docs, owner, sibs, titles = build_corpus(items, G, page, fetch)
    bm = BM25(docs)
    by_title = {}
    for i, t in enumerate(owner):
        by_title.setdefault(t, set()).add(i)
    print(f"{a.graph}: retrieval corpus of {len(docs):,} chunks from {len(titles):,} pages")

    # ---- the lookup pipeline, pass 1: read the source's page, decide which pages to open
    plan = {}
    for it in items:
        r1, r2 = it["pair"].split(" -> ")
        tb = G.tgt_type(r1)
        text1 = " ".join(bm.top(it["question"], 3, by_title.get(it["a"], set()))) or it["passage_1"]
        low = text1.lower()
        named = [n for n in mentioned(text1, low, G.inn[r1]) if n.lower() != it["a"].lower()][:4]
        fams = [f for f in mentioned(text1, low, G.children[tb]) if f not in named][:3]
        cands = []
        if not named:
            for f in fams:
                cands += sorted(G.candidates(f, tb, r1))[:a.max_candidates]
        plan[it["id"]] = (text1, named, fams, list(dict.fromkeys(cands))[:a.max_candidates + 10])
    fetch([c for _t, named, _f, cands in plan.values() for c in named + cands])
    # pass 2: confirm family candidates on their own pages, then read the bridges' pages
    need_opts, stage = [], {}
    for it in items:
        r1, r2 = it["pair"].split(" -> ")
        ta, tc = G.src_type(r1), G.tgt_type(r2)
        text1, named, fams, cands = plan[it["id"]]
        own_a = names.sets(it["a"], ta)[0][2]
        confirmed = [c for c in cands if page(c) and passage_state(page(c), [own_a] * 3) == "named"][:4]
        bridges = named or confirmed
        opts = [o for o in it["options"] if o != it["options"][-1]]
        osets = {o: names.sets(o, tc)[0][2] for o in opts}
        got = []
        for b in bridges:
            if not page(b):
                continue
            hit = [o for o in opts if passage_state(page(b), [osets[o]] * 3) == "named"]
            if hit:
                phrases = [p for o in hit for p in osets[o]]
                got.append(f"From the page of {b}: " + snippet(page(b), phrases, lead=200, win=220, cap=700, clean=False).strip())
        stage[it["id"]] = (text1, named, fams, confirmed, bridges, got, opts)
        if bridges and not got:
            need_opts += opts
    fetch(need_opts)
    n_named = n_fam = n_conf = n_ev = 0
    for it in items:
        r1, r2 = it["pair"].split(" -> ")
        tb, tc = G.tgt_type(r1), G.tgt_type(r2)
        text1, named, fams, confirmed, bridges, got, opts = stage[it["id"]]
        if bridges and not got:                      # look on the options' pages for a bridge
            for o in opts:
                for b in bridges:
                    own_b = names.sets(b, tb)[0][2]
                    if page(o) and passage_state(page(o), [own_b] * 3) == "named":
                        got.append(f"From the page of {o}: " + snippet(page(o), own_b, lead=0, win=220, cap=500, clean=False).strip())
                        break
        it["agent"] = [text1] + got[:5]
        it["agent_trace"] = {"named": named, "families": fams, "confirmed": confirmed, "passages": len(got)}
        it["rag"] = bm.top(it["question"], a.k)
        n_named += bool(named)
        n_fam += bool(fams and not named)
        n_conf += bool(confirmed)
        n_ev += bool(got)
        # ---- names for open-ended scoring
        valid = sorted(G.valid_answers(it["a"], r1, r2))[:300]
        sets_c, fams_c = names.sets(it["c"], tc)
        it["open_correct"] = sorted(set(sets_c[2]) | set(valid) | {s for v in valid[:60] for s in G.syn.get(tc, {}).get(v, [])[:3]})
        it["open_family"] = sorted({p for _f, phr in fams_c for p in phr})
        it["open_wrong"] = [o for o in opts if o != it["c"]]
    for p in files:
        with open(p, "w", encoding="utf-8") as fh:
            for it in data[p]:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    n = len(items)
    print(f"{a.graph}: lookup pipeline on {n} items: names a bridge in {n_named}, only a family in {n_fam}, "
          f"confirms a family candidate in {n_conf}, ends with a passage that mentions an option in {n_ev}")


if __name__ == "__main__":
    main()
