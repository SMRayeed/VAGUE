#!/usr/bin/env python3
"""Sample two-hop chains from Wikidata and write them in the layout chain_census.py reads.

    python3 prep_wikidata.py --out work/wikidata --cache cache/sparql

For every chain in wikidata_chains.py:
  1. take up to --pool edges of the anchor property (one plain triple pattern, so the query is cheap);
  2. keep bridges that have an English Wikipedia article, up to --bridges of them, chosen at random;
  3. fetch their outgoing r2 edges and incoming r1 edges (at most --in-cap sources per bridge);
  4. for the sampled sources, fetch all their other bridges and those bridges' answers, so that the set of valid
     answers for a question is complete;
  5. fetch the family of every bridge and answer (two levels), and up to --siblings members of each family, which
     become the sibling distractors and the candidate lists.
Entities are named by their English Wikipedia title, so the name is the page; the Wikidata label is kept as a
synonym when it differs.

Every query is a single triple pattern, alone or joined to a VALUES list, so none should reach the query
service's time limit. Results are cached on disk; a rerun resumes. A chain that fails is reported and skipped.

Writes edges.csv, nodes.csv, parents_<type>.csv, synonyms_<type>.json, spec.json, chains.csv.
Standard library only.
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wikidata_chains import CHAINS, TYPES  # noqa: E402

ENDPOINT = "https://query.wikidata.org/sparql"
PREFIX = ("PREFIX wd: <http://www.wikidata.org/entity/>\nPREFIX wdt: <http://www.wikidata.org/prop/direct/>\n"
          "PREFIX schema: <http://schema.org/>\nPREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n")
ENT = "http://www.wikidata.org/entity/"
SKIP_TITLE = ("List of ", "Lists of ", "Category:", "Template:", "Wikipedia:", "Portal:")


class Sparql:
    def __init__(self, cache, contact="", gap=1.0, endpoint=ENDPOINT):
        self.cache, self.gap, self.endpoint, self.last, self.n = cache, gap, endpoint, 0.0, 0
        self.ua = "AraChainCensus/1.0 (research script; one query at a time)" + (f" ({contact})" if contact else "")
        os.makedirs(cache, exist_ok=True)

    def run(self, query):
        """Result rows as dicts of plain strings. Raises RuntimeError when the service will not answer."""
        path = os.path.join(self.cache, hashlib.sha1(query.encode()).hexdigest() + ".json")
        if os.path.exists(path):
            return json.load(open(path, encoding="utf-8"))
        rows = self._ask(query)
        tmp = path + ".tmp"
        json.dump(rows, open(tmp, "w", encoding="utf-8"))
        os.replace(tmp, path)
        return rows

    def _ask(self, query):
        data = urllib.parse.urlencode({"query": PREFIX + query}).encode()
        for attempt in range(6):
            wait = self.gap - (time.time() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            self.n += 1
            try:
                req = urllib.request.Request(self.endpoint, data=data, headers={
                    "User-Agent": self.ua, "Accept": "application/sparql-results+json", "Accept-Encoding": "gzip"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    raw = r.read()
                    if r.headers.get("Content-Encoding") == "gzip":
                        raw = gzip.decompress(raw)
                body = json.loads(raw)
                return [{k: v["value"] for k, v in b.items()} for b in body["results"]["bindings"]]
            except urllib.error.HTTPError as e:
                ra = e.headers.get("Retry-After") if e.headers else None
                pause = float(ra) if ra and str(ra).strip().isdigit() else 10.0 * (2 ** attempt)
                if e.code in (429, 500, 502, 503, 504):
                    print(f"    query service said {e.code}; waiting {min(pause, 300):.0f}s", file=sys.stderr)
                    time.sleep(min(pause, 300))
                    continue
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:300]!r}")
            except Exception as e:                      # noqa: BLE001
                print(f"    query failed ({str(e)[:80]}); retrying", file=sys.stderr)
                time.sleep(10.0 * (2 ** attempt))
        raise RuntimeError("the query service did not answer after six tries")


def qid(uri):
    return uri[len(ENT):] if uri.startswith(ENT + "Q") else None


def chunks(seq, n):
    seq = list(seq)
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


class Wikidata:
    def __init__(self, sp, batch=150):
        self.sp, self.batch = sp, batch
        self.info = {}          # qid -> (title or "", label or "")

    def pool(self, prop, limit):
        rows = self.sp.run(f"SELECT ?s ?o WHERE {{ ?s wdt:{prop} ?o }} LIMIT {limit}")
        return [(qid(r["s"]), qid(r["o"])) for r in rows if qid(r["s"]) and qid(r["o"])]

    def out_edges(self, subjects, props, limit=60000, batch=None):
        """(s, prop, o) for the given subjects."""
        res = []
        pv = " ".join("wdt:" + p for p in props)
        for group in chunks(sorted(set(subjects)), batch or self.batch):
            vals = " ".join("wd:" + q for q in group)
            rows = self.sp.run(f"SELECT ?s ?p ?o WHERE {{ VALUES ?s {{ {vals} }} VALUES ?p {{ {pv} }} ?s ?p ?o }} LIMIT {limit}")
            res += [(qid(r["s"]), r["p"].rsplit("/", 1)[1], qid(r["o"])) for r in rows if qid(r["s"]) and qid(r["o"])]
        return res

    def in_edges(self, objects, props, limit=20000, batch=40):
        """(s, prop, o) for the given objects; the limit is per batch, so hubs do not flood the result."""
        res = []
        pv = " ".join("wdt:" + p for p in props)
        for group in chunks(sorted(set(objects)), batch):
            vals = " ".join("wd:" + q for q in group)
            rows = self.sp.run(f"SELECT ?s ?p ?o WHERE {{ VALUES ?o {{ {vals} }} VALUES ?p {{ {pv} }} ?s ?p ?o }} LIMIT {limit}")
            res += [(qid(r["s"]), r["p"].rsplit("/", 1)[1], qid(r["o"])) for r in rows if qid(r["s"]) and qid(r["o"])]
        return res

    def describe(self, ids):
        """Fill self.info with the English Wikipedia title and the English label of each id."""
        todo = [q for q in dict.fromkeys(ids) if q not in self.info]
        for group in chunks(todo, self.batch):
            vals = " ".join("wd:" + q for q in group)
            rows = self.sp.run(
                f"SELECT ?e ?title ?label WHERE {{ VALUES ?e {{ {vals} }} "
                f"OPTIONAL {{ ?art schema:about ?e ; schema:isPartOf <https://en.wikipedia.org/> ; schema:name ?title }} "
                f"OPTIONAL {{ ?e rdfs:label ?label FILTER(LANG(?label) = \"en\") }} }}")
            for q in group:
                self.info.setdefault(q, ("", ""))
            for r in rows:
                q = qid(r["e"])
                if q:
                    t = r.get("title", "")
                    if t.startswith(SKIP_TITLE):
                        t = ""
                    self.info[q] = (t or self.info[q][0], r.get("label", "") or self.info[q][1])

    def has_page(self, q):
        return bool(self.info.get(q, ("", ""))[0])


class Namer:
    """One name per entity: its Wikipedia title, else its label. Two entities never share a name."""
    def __init__(self, wd):
        self.wd, self.name_of, self.taken = wd, {}, {}

    def __call__(self, q):
        if q in self.name_of:
            return self.name_of[q]
        title, label = self.wd.info.get(q, ("", ""))
        n = (title or label).strip()
        if not n:
            return None
        if self.taken.get(n.lower(), q) != q:
            n = f"{n} ({q})"
        self.taken[n.lower()] = q
        self.name_of[q] = n
        return n


def one_chain(wd, chain, a, rng):
    cid, topic, a_kind, (p1, w1), tb, (p2, w2), tc, anchor, _question = chain
    pool = wd.pool(p1 if anchor == 1 else p2, a.pool)
    cand = sorted({o for _s, o in pool} if anchor == 1 else {s for s, _o in pool})
    rng.shuffle(cand)
    cand = cand[:a.bridges * 4]
    wd.describe(cand)
    bridges = [b for b in cand if wd.has_page(b)]
    out2 = defaultdict(set)
    for s, _p, o in wd.out_edges(bridges, [p2]):
        out2[s].add(o)
    bridges = [b for b in bridges if out2[b]][:a.bridges * 2]
    in1 = defaultdict(set)
    for s, _p, o in wd.in_edges(bridges, [p1]):
        in1[o].add(s)
    for b in bridges:                      # look up only a few candidates per bridge: hubs have thousands
        some = sorted(in1[b])
        rng.shuffle(some)
        in1[b] = set(some[:a.in_cap * 3])
    wd.describe({s for b in bridges for s in in1[b]})
    for b in bridges:
        ok = sorted(s for s in in1[b] if wd.has_page(s))
        rng.shuffle(ok)
        in1[b] = set(ok[:a.in_cap])
    bridges = [b for b in bridges if in1[b]][:a.bridges]
    for b in bridges:
        o = sorted(out2[b])
        rng.shuffle(o)
        out2[b] = set(o[:a.out_cap])
    sources = sorted({s for b in bridges for s in in1[b]})
    # every other bridge of the sampled sources, and its answers, so valid answers are complete
    e1 = {(s, b) for b in bridges for s in in1[b]}
    for s, _p, o in wd.out_edges(sources, [p1]):
        e1.add((s, o))
    e2 = {(b, c) for b in bridges for c in out2[b]}
    extra = sorted({b for _s, b in e1} - set(bridges))
    for s, _p, o in wd.out_edges(extra, [p2]):
        e2.add((s, o))
    wd.describe({x for e in e1 | e2 for x in e})
    return {"id": cid, "topic": topic, "tb": tb, "tc": tc, "e1": e1, "e2": e2, "bridges": bridges,
            "r1": f"{cid}|{w1}", "r2": f"{cid}|{w2}", "a_kind": a_kind}


def families(wd, members_by_type, a, rng):
    """{type: {(child, parent)}} over two levels, plus sampled siblings under each first-level parent."""
    pairs = defaultdict(set)
    extra_nodes = defaultdict(set)
    for typ, members in members_by_type.items():
        props = [p for p, _ in TYPES[typ]]
        sib_props = [p for p, sib in TYPES[typ] if sib]
        level, seen = set(members), set(members)
        first_parents = set()
        for depth in range(2):
            nxt = set()
            for s, p, o in wd.out_edges(level, props):
                if s != o:
                    pairs[typ].add((s, o))
                    nxt.add(o)
                    if depth == 0 and p in sib_props:
                        first_parents.add(o)
            level = nxt - seen
            seen |= nxt
        if first_parents and sib_props:
            kids = defaultdict(list)
            for s, _p, o in wd.in_edges(first_parents, sib_props, limit=4000, batch=20):
                kids[o].append(s)
            for par, ks in kids.items():
                ks = sorted(set(ks))
                rng.shuffle(ks)
                for k in ks[:a.siblings]:
                    pairs[typ].add((k, par))
                    extra_nodes[typ].add(k)
        wd.describe({x for pr in pairs[typ] for x in pr})
    return pairs, extra_nodes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="cache/sparql")
    ap.add_argument("--chains", default="", help="comma list of chain ids; default all")
    ap.add_argument("--pool", type=int, default=40000, help="edges of the anchor property to draw bridges from")
    ap.add_argument("--bridges", type=int, default=500, help="bridges kept per chain")
    ap.add_argument("--in-cap", type=int, default=8, help="sources kept per bridge")
    ap.add_argument("--out-cap", type=int, default=30, help="answers kept per bridge")
    ap.add_argument("--siblings", type=int, default=12, help="members sampled per family")
    ap.add_argument("--contact", default="")
    ap.add_argument("--endpoint", default=ENDPOINT)
    ap.add_argument("--gap", type=float, default=0.5, help="seconds between queries")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--depth", type=int, default=2, choices=[1, 2], help="family levels the census climbs")
    ap.add_argument("--chain-set", default="", help="an extension set from wikidata_chains_ext.py (corporate, scholar, chem)")
    a = ap.parse_args()
    global CHAINS, TYPES
    if a.chain_set:
        from wikidata_chains_ext import SETS
        CHAINS, TYPES = SETS[a.chain_set]
    backend = Sparql(a.cache, a.contact, a.gap, a.endpoint)
    if os.environ.get("ARA_FAKE_SPARQL"):          # tests: answer from a local triple file
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
        from fake_sparql import FakeSparql
        backend = FakeSparql(os.environ["ARA_FAKE_SPARQL"])
    wd = Wikidata(backend)
    want = {c.strip() for c in a.chains.split(",") if c.strip()}
    done, failed = [], []
    for chain in CHAINS:
        if want and chain[0] not in want:
            continue
        t0 = time.time()
        try:
            r = one_chain(wd, chain, a, random.Random(f"{a.seed}-{chain[0]}"))
        except Exception as e:                          # noqa: BLE001
            failed.append((chain[0], str(e)[:200]))
            print(f"  {chain[0]:<8} FAILED: {str(e)[:200]}", flush=True)
            continue
        done.append(r)
        print(f"  {r['id']:<8} {r['topic']:<11} {len(r['bridges']):>5} bridges  {len(r['e1']):>7,} first-hop edges  "
              f"{len(r['e2']):>7,} second-hop edges  {time.time() - t0:5.0f}s", flush=True)
    if not done:
        sys.exit("no chain could be sampled; see the messages above")

    members = defaultdict(set)
    for r in done:
        members[r["tb"]].update(b for _s, b in r["e1"])
        members[r["tc"]].update(c for _b, c in r["e2"])
    try:
        fam, extra_nodes = families(wd, members, a, random.Random(a.seed))
    except Exception as e:                              # noqa: BLE001
        sys.exit(f"family queries failed: {e}")

    name = Namer(wd)
    for r in done:                                      # sources and bridges first, so pages keep their titles
        for s, b in sorted(r["e1"]):
            name(s), name(b)
    os.makedirs(a.out, exist_ok=True)
    nodes, relations, pairs, about, n_edges = defaultdict(set), {}, [], {}, 0
    with open(os.path.join(a.out, "edges.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "target", "relation"])
        for r in done:
            relations[r["r1"]] = [r["a_kind"], r["tb"]]
            relations[r["r2"]] = [r["tb"], r["tc"]]
            pairs.append([r["r1"], r["r2"]])
            about[f"{r['r1']} -> {r['r2']}"] = f"{r['topic']}: {r['a_kind']} -> {r['tb']} -> {r['tc']}"
            for rel, edges, ts, tt in ((r["r1"], r["e1"], None, r["tb"]), (r["r2"], r["e2"], r["tb"], r["tc"])):
                for s, t in sorted(edges):
                    ns, nt_ = name(s), name(t)
                    if ns and nt_ and ns != nt_:
                        w.writerow([ns, nt_, rel])
                        n_edges += 1
                        nodes[tt].add(nt_)
                        nodes[ts or r["a_kind"]].add(ns)
    for typ in TYPES:
        rows = set()
        for c, p in fam.get(typ, ()):
            nc, np_ = name(c), name(p)
            if nc and np_ and nc.lower() != np_.lower():
                rows.add((nc, np_))
        for q in extra_nodes.get(typ, ()):
            if name(q):
                nodes[typ].add(name(q))
        if not rows and typ not in nodes:
            continue
        with open(os.path.join(a.out, f"parents_{typ}.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["child", "parent"])
            w.writerows(sorted(rows))
        with_parent = {c for c, _ in rows}
        print(f"  {typ:<9} {len(nodes[typ]):>7,} entities, {sum(1 for n in nodes[typ] if n in with_parent):>7,} with a family, "
              f"{len(rows):>7,} child-parent rows")
    syn = defaultdict(dict)
    typ_of = {n: t for t, ns in nodes.items() for n in ns}
    for q, n in name.name_of.items():
        label = wd.info.get(q, ("", ""))[1]
        base = n.split(" (")[0]
        extra = [x for x in dict.fromkeys([label, base]) if x and x.lower() != n.lower() and len(x) >= 4]
        if extra:
            syn[typ_of.get(n, "other")][n] = extra
    for typ in set(TYPES) | set(syn):
        if typ in syn:
            json.dump(syn[typ], open(os.path.join(a.out, f"synonyms_{typ}.json"), "w", encoding="utf-8"))
    with open(os.path.join(a.out, "nodes.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "type"])
        for t in sorted(nodes):
            w.writerows((n, t) for n in sorted(nodes[t]))
    json.dump({"relations": relations, "pairs": pairs, "depth": a.depth, "about": about},
              open(os.path.join(a.out, "spec.json"), "w", encoding="utf-8"), indent=1)
    print(f"wrote {a.out}: {n_edges:,} edges, {len(done)} chains, {getattr(backend, 'n', 0):,} new queries"
          + (f"; FAILED: {', '.join(c for c, _ in failed)}" if failed else ""))


if __name__ == "__main__":
    main()
