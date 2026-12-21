#!/usr/bin/env python3
"""How many two-hop chains exist in each cell of the grid? The first go or no-go gate. No GPU.

A chain is A -r1-> B -r2-> C. Hop 1 is read on A's Wikipedia page (does it name B, only B's family, or nothing?)
and hop 2 on B's page (the same question about C). That gives a 3 x 3 grid of (hop-1 state, hop-2 state).

    python3 chain_census.py --graph hetionet --work work/hetionet --stage graph
    python3 chain_census.py --graph hetionet --work work/hetionet --stage text \\
        --wiki-cache cache/wiki --names-cache cache/names --out results/hetionet

Stage `graph` needs no text: chains per relation pair, how many are the only path from A to C, and how many have a
hierarchy on both targets and enough sibling distractors.

Stage `text` samples bridges at random, fetches the pages, and labels both hops:
  1. take bridges B in random order until --bridges of them have a real page (--min-chars);
  2. for each, measure up to --out-per-bridge edges B -> C on B's page (one page serves them all) and up to
     --in-per-bridge edges A -> B, each on its own A page;
  3. every (A, B, C) through a sampled bridge is a measured chain. Its weight scales the sample back to the whole
     graph, so the grid is reported both as counts in the sample and as projected totals.

Page states use VAGUE-Page's matcher (name_tiers.py) on cleaned text, with three additions: ontology synonyms count
as the entity's names, redirects to an ancestor's article count as the family's names, and an alias is dropped
when it is another graph entity or when the entity's title only redirects to its family's article. The column
tier_page keeps VAGUE-Page's exact rule on raw page source, for comparison with VAGUE-Page's rates.

Also measured, because the agent paper needs them: the size of the family's candidate list, and reverse evidence
(does B's page name A; does C's page name B).

Outputs in --out: census_graph.csv, census_edges.csv, census_chains.csv, census.txt.
Needs name_tiers.py, cleantext.py and graphs.py beside it. Standard library only.
"""
import argparse
import csv
import json
import os
import random
import re
import statistics
import sys
import urllib.parse
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import name_tiers as nt  # noqa: E402
from cleantext import clean_wikitext  # noqa: E402
from graphs import GRAPHS  # noqa: E402

csv.field_size_limit(min(2**31 - 1, sys.maxsize))
STATES = ["named", "family", "silent"]
KEY_CELLS = [("named", "named"), ("named", "family"), ("family", "named"), ("family", "family")]
BINOMIAL = re.compile(r"^[A-Z][a-z]+ [a-z][a-z-]+$")


def state_of(tier):
    return "named" if tier <= 2 else "family" if tier == 3 else "silent"


# ------------------------------------------------------------------------------------------------------ graph
class Graph:
    def __init__(self, work, spec):
        self.spec = spec
        self.depth = spec.get("depth", 2)
        self.binomials = spec.get("binomials", False)
        self.out = defaultdict(lambda: defaultdict(set))
        self.inn = defaultdict(lambda: defaultdict(set))
        merged = defaultdict(list)
        for new, parts in spec.get("merge", {}).items():
            for p in parts:
                merged[p].append(new)
        with open(os.path.join(work, "edges.csv"), newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                # a merged relation (GloBI: feedsOn = eats or preysOn) receives the edges of its parts
                for rel in [r["relation"]] + merged.get(r["relation"], []):
                    if rel in spec["relations"]:
                        self.out[rel][r["source"]].add(r["target"])
                        self.inn[rel][r["target"]].add(r["source"])
        self.nodes = defaultdict(set)
        with open(os.path.join(work, "nodes.csv"), newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                self.nodes[r["type"]].add(r["name"])
        self.nodes_low = {t: {n.lower() for n in v} for t, v in self.nodes.items()}
        self.parents, self.children, self.syn = {}, {}, {}
        for typ in {t for pair in spec["relations"].values() for t in pair}:
            par, kid = defaultdict(list), defaultdict(set)
            p = os.path.join(work, f"parents_{typ}.csv")
            if os.path.exists(p):
                with open(p, newline="", encoding="utf-8") as fh:
                    for r in csv.DictReader(fh):
                        par[r["child"]].append(r["parent"])
                        kid[r["parent"]].add(r["child"])
            self.parents[typ] = {k: sorted(set(v)) for k, v in par.items()}
            self.children[typ] = kid
            s = os.path.join(work, f"synonyms_{typ}.json")
            self.syn[typ] = json.load(open(s, encoding="utf-8")) if os.path.exists(s) else {}

    def tgt_type(self, rel):
        return self.spec["relations"][rel][1]

    def src_type(self, rel):
        return self.spec["relations"][rel][0]

    def climb(self, name, typ, depth=None):
        return [x["scientific"] for x in nt.climb(name, self.parents[typ], self.depth if depth is None else depth)]

    def descend(self, name, typ, depth):
        out, frontier = set(), [name]
        for _ in range(depth):
            nxt = []
            for n in frontier:
                for c in self.children[typ].get(n, ()):
                    if c not in out:
                        out.add(c)
                        nxt.append(c)
            frontier = nxt
        return out

    def lineage(self, name, typ):
        return {x.lower() for x in self.climb(name, typ, 12)} | {x.lower() for x in self.descend(name, typ, 12)}

    def valid_answers(self, a, r1, r2):
        """Every C' that A reaches through the two relations, by any bridge."""
        v = set()
        for b in self.out[r1].get(a, ()):
            v |= self.out[r2].get(b, set())
        return v

    def n_paths(self, a, c, r1, r2):
        return len(self.out[r1].get(a, set()) & self.inn[r2].get(c, set()))

    def n_distractors(self, c, typ, bad, bad2=frozenset(), need=4):
        """VAGUE-Page's rule: siblings first, then one level further up; never a valid answer or C's own lineage.
        Distractors must be graph entities of C's type, so the graph could have recorded them and did not."""
        leaf = self.binomials and bool(BINOMIAL.match(c))
        pool = self.nodes_low.get(typ, set())
        found = set()
        for up_depth in (1, 2):
            for up in self.climb(c, typ, up_depth):
                cands = self.children[typ].get(up, ())
                if leaf and up_depth == 2:
                    cands = {g for x in cands for g in self.children[typ].get(x, ())}
                for x in cands:
                    if leaf and not BINOMIAL.match(x):
                        continue
                    xl = x.lower()
                    if xl in pool and xl not in bad and xl not in bad2:
                        found.add(x)
            if len(found) >= need:
                break
        return len(found)

    def distractors(self, c, typ, bad, bad2=frozenset(), k=4):
        """Up to k distractor names by the same rule as n_distractors, nearest relatives first."""
        leaf = self.binomials and bool(BINOMIAL.match(c))
        pool = self.nodes_low.get(typ, set())
        out = []
        for up_depth in (1, 2):
            level = set()
            for up in self.climb(c, typ, up_depth):
                cands = self.children[typ].get(up, ())
                if leaf and up_depth == 2:
                    cands = {g for x in cands for g in self.children[typ].get(x, ())}
                for x in cands:
                    xl = x.lower()
                    if (not leaf or BINOMIAL.match(x)) and xl in pool and xl not in bad and xl not in bad2 and x not in out:
                        level.add(x)
            out += sorted(level)
            if len(out) >= k:
                break
        return out

    def candidates(self, fam, typ, rel):
        """The list an ontology lookup of `fam` returns: its descendants down to `depth` levels that the
        relation has as targets."""
        return {x for x in self.descend(fam, typ, self.depth) if x in self.inn[rel]}


def graph_stage(G, pairs, rng, rows_out, say):
    say("\n=== Chains in the graph (no text)")
    say(f"{'pair':<38}{'bridges':>9}{'chains':>12}{'one path':>10}{'B has family':>14}{'C has family':>14}{'buildable':>11}")
    for r1, r2 in pairs:
        bridges = sorted(b for b in G.inn[r1] if b in G.out[r2])
        sizes = [len(G.inn[r1][b]) * len(G.out[r2][b]) for b in bridges]
        n_chains = sum(sizes)
        if not n_chains:
            say(f"{r1 + ' -> ' + r2:<38}{0:>9}{0:>12}")
            continue
        tb, tc = G.tgt_type(r1), G.tgt_type(r2)
        n_s = min(20000, n_chains)
        picks = rng.choices(range(len(bridges)), weights=sizes, k=n_s)
        uniq = bfam = cfam = build = n_build_checked = 0
        lists = {}
        for j, bi in enumerate(picks):
            b = bridges[bi]
            if b not in lists:
                lists[b] = (sorted(G.inn[r1][b]), sorted(G.out[r2][b]))
            a = rng.choice(lists[b][0])
            c = rng.choice(lists[b][1])
            u = G.n_paths(a, c, r1, r2) == 1
            hb = bool(G.parents[tb].get(b))
            hc = bool(G.parents[tc].get(c))
            uniq += u
            bfam += hb
            cfam += hc
            if j < 3000:
                n_build_checked += 1
                if u and hb and hc:
                    bad = {x.lower() for x in G.valid_answers(a, r1, r2)} | {a.lower(), b.lower()}
                    build += G.n_distractors(c, tc, bad, G.lineage(c, tc)) >= 4
        row = {"pair": f"{r1} -> {r2}", "bridges": len(bridges), "chains": n_chains,
               "sources": len({a for b in bridges for a in G.inn[r1][b]}),
               "answers": len({c for b in bridges for c in G.out[r2][b]}),
               "pct_one_path": round(100 * uniq / n_s, 1), "pct_bridge_has_family": round(100 * bfam / n_s, 1),
               "pct_answer_has_family": round(100 * cfam / n_s, 1),
               "pct_buildable": round(100 * build / n_build_checked, 1),
               "est_buildable": int(n_chains * build / n_build_checked)}
        rows_out.append(row)
        say(f"{row['pair']:<38}{row['bridges']:>9,}{n_chains:>12,}{row['pct_one_path']:>9.1f}%{row['pct_bridge_has_family']:>13.1f}%"
            f"{row['pct_answer_has_family']:>13.1f}%{row['est_buildable']:>11,}")
    say("one path: A reaches C through one bridge only. buildable: one path, a family on both targets, and at least "
        "four sibling distractors for C.\nThese are upper bounds; the text stage says how many fall in each cell.")


# ------------------------------------------------------------------------------------------------------ names
def fetch_final_titles(fx, names, cache, batch=50):
    """Cache the article title each name resolves to ('' when there is no article). A species title that
    resolves to its genus article has no page of its own, and the genus article's redirects are not its names."""
    todo = [n for n in dict.fromkeys(names) if nt.read_names(cache, "final", n) is None]
    for group in nt.chunks(todo, batch):
        q = urllib.parse.urlencode({"action": "query", "titles": "|".join(group), "redirects": "1",
                                    "format": "json", "formatversion": "2", "maxlag": "5"})
        body = fx.get(f"{nt.WIKI_API}?{q}")
        if body is None:
            continue
        query = body.get("query", {}) or {}
        fwd = {}
        for m in (query.get("normalized") or []):
            fwd[m.get("from")] = m.get("to")
        for m in (query.get("redirects") or []):
            for k, v in list(fwd.items()):
                if v == m.get("from"):
                    fwd[k] = m.get("to")
            fwd.setdefault(m.get("from"), m.get("to"))
        missing = {p.get("title") for p in (query.get("pages") or []) if p.get("missing") or p.get("invalid")}
        for asked in group:
            final = fwd.get(asked, asked)
            nt.write_names(cache, "final", asked, {"final": "" if final in missing else final})


class Names:
    def __init__(self, G, cache, anc_alias_cap=6):
        self.G, self.cache, self.cap = G, cache, anc_alias_cap
        self.dropped = Counter()
        self._raw, self._safe = {}, {}

    def raw_aliases(self, e):
        if e not in self._raw:
            self._raw[e] = list((nt.read_names(self.cache, "redir", e) or {}).get("vernacular", []))
        return self._raw[e]

    def aliases(self, e, typ):
        """Redirect titles that are safe to treat as names of `e`."""
        if (e, typ) in self._safe:
            return self._safe[(e, typ)]
        al, out = self.raw_aliases(e), []
        if al:
            anc = {x.lower() for x in self.G.climb(e, typ, 4)}
            fin = (nt.read_names(self.cache, "final", e) or {}).get("final")
            if fin and fin.lower() != e.lower() and fin.lower() in anc:
                self.dropped["title redirects to the family's article"] += len(al)
                al = []
            pool = self.G.nodes_low.get(typ, set())
            for x in al:
                xl = x.lower()
                if xl in anc:
                    self.dropped["alias is an ancestor"] += 1
                elif xl in pool and xl != e.lower():
                    self.dropped["alias is another graph entity"] += 1
                else:
                    out.append(x)
        self._safe[(e, typ)] = out
        return out

    def sets(self, e, typ):
        """(four cumulative match sets, [(family name, its phrases)] nearest first)."""
        G = self.G
        syn = G.syn.get(typ, {})
        own = {"synonyms": list(syn.get(e, [])), "vernacular": self.aliases(e, typ), "ancestors": []}
        own_low = {e.lower()} | {x.lower() for x in own["synonyms"] + own["vernacular"]}
        fams = []
        for anc in nt.climb(e, G.parents.get(typ, {}), G.depth):
            p = anc["scientific"]
            extra = [x for x in list(syn.get(p, []))[:4] + self.aliases(p, typ)[:self.cap] if x.lower() not in own_low]
            anc["vernacular"] = extra
            own["ancestors"].append(anc)
            fams.append((p, [p] + extra))
        return nt.tier_sets(e, own), fams

    def sets_page(self, e, typ):
        n = {"synonyms": [], "vernacular": self.raw_aliases(e),
             "ancestors": nt.climb(e, self.G.parents.get(typ, {}), self.G.depth)}
        return nt.tier_sets(e, n)


class Page:
    """One article: raw source, cleaned prose, and a cheap pre-test before the regular expression."""
    def __init__(self, raw):
        self.raw = raw
        self.clean = clean_wikitext(raw)
        self.low = {"raw": raw.lower(), "clean": self.clean.lower()}

    def mentions(self, phrase, which="clean"):
        p = phrase.strip()
        if len(p) < 4 or p.split()[0].lower() not in self.low[which]:
            return False
        return nt.mentions(self.clean if which == "clean" else self.raw, p)

    def tier(self, sets, which="clean"):
        seen = set()
        for k, s in enumerate(sets):
            for p in s:
                if p.lower() in seen:
                    continue
                seen.add(p.lower())
                if self.mentions(p, which):
                    return k
        return 4


# ------------------------------------------------------------------------------------------------------- text
def text_stage(G, a, pair, rng, fx, edge_rows, chain_rows, say):
    r1, r2 = pair
    ta, tb, tc = G.src_type(r1), G.tgt_type(r1), G.tgt_type(r2)
    label = f"{r1} -> {r2}"
    bridges = sorted(b for b in G.inn[r1] if b in G.out[r2])
    if not bridges:
        say(f"\n=== {label}: no chains")
        return None
    rng.shuffle(bridges)
    pages = {}

    def page(name):
        if name not in pages:
            raw = nt.read_article(a.wiki_cache, name)
            pages[name] = None if raw is None else (Page(raw) if len(raw) >= a.min_chars else False)
        return pages[name]     # None: not fetched; False: no article or a stub; Page: usable

    # 1. bridges, in random order, until enough have a page
    meas, examined, nopage_mass, i = [], 0, 0.0, 0
    while len(meas) < a.bridges and i < len(bridges):
        chunk = bridges[i:i + max(64, a.bridges)]
        if fx:
            nt.fetch_articles(fx, chunk, a.wiki_cache)
        for b in chunk:
            i += 1
            pg = page(b)
            if pg is None:
                continue
            examined += 1
            if pg is False:
                nopage_mass += len(G.inn[r1][b]) * len(G.out[r2][b])
            else:
                meas.append(b)
                if len(meas) >= a.bridges:
                    break
    if not meas:
        say(f"\n=== {label}: none of {i:,} bridges has a cached page" + ("" if fx else " (offline)"))
        return None
    scale = len(bridges) / examined

    # 2. edges around each bridge
    ins, outs = {}, {}
    for b in meas:
        x = sorted(G.inn[r1][b])
        rng.shuffle(x)
        ins[b] = x[:a.in_per_bridge]
        y = sorted(G.out[r2][b])
        rng.shuffle(y)
        outs[b] = y[:a.out_per_bridge]
    all_a = sorted({x for b in meas for x in ins[b]})
    all_c = sorted({y for b in meas for y in outs[b]})
    # chance level: every measured edge is paired with a target the graph does not link to its source
    pool = {r1: sorted(G.inn[r1]), r2: sorted(G.inn[r2])}
    lineage, neg = {}, {}

    def pick_neg(src, tgt, rel, typ):
        if (tgt, typ) not in lineage:
            lineage[(tgt, typ)] = G.lineage(tgt, typ)
        for _ in range(12):
            n = rng.choice(pool[rel])
            if n not in G.out[rel][src] and n.lower() != src.lower() and n.lower() not in lineage[(tgt, typ)]:
                return n
        return None

    for b in meas:
        for c in outs[b]:
            neg[(b, c, 2)] = pick_neg(b, c, r2, tc)
        for x in ins[b]:
            neg[(x, b, 1)] = pick_neg(x, b, r1, tb)
    if fx:
        nt.fetch_articles(fx, all_a, a.wiki_cache)
        need = set(all_a) | set(all_c) | set(meas)
        for typ, ents in ((tb, list(meas) + [n for k, n in neg.items() if k[2] == 1 and n]),
                          (tc, all_c + [n for k, n in neg.items() if k[2] == 2 and n])):
            for e in ents:
                need.add(e)
                need.update(G.climb(e, typ))
        need = sorted(need)
        nt.fetch_redirect_names(fx, need, a.names_cache)
        fetch_final_titles(fx, need, a.names_cache)
    for b in meas:
        ins[b] = [x for x in ins[b] if page(x) is not None]
    names = Names(G, a.names_cache)

    def measure(src, tgt, rel, typ, hop):
        pg = page(src)
        sets, fams = names.sets(tgt, typ)
        tier = pg.tier(sets)
        fam, fam_size = "", ""
        if tier == 3:
            fam = next((f for f, phr in fams if any(pg.mentions(p) for p in phr)), "")
            fam_size = len(G.candidates(fam, typ, rel) | {tgt}) if fam else ""
        n = neg.get((src, tgt, hop))
        floor = pg.tier(names.sets(n, typ)[0]) if n else ""
        row = {"pair": label, "hop": hop, "relation": rel, "source": src, "target": tgt, "tier": tier,
               "state": state_of(tier), "family": fam, "family_size": fam_size,
               "tier_page": pg.tier(names.sets_page(tgt, typ), "raw"), "floor_tier": floor,
               "page_chars": len(pg.clean), "reverse": ""}
        edge_rows.append(row)
        return row

    hop2 = {(b, c): measure(b, c, r2, tc, 2) for b in meas for c in outs[b]}
    hop1 = {(x, b): measure(x, b, r1, tb, 1) for b in meas for x in ins[b] if page(x)}

    # 3. reverse evidence: B's page names A; C's page names B (asked where the forward state is family)
    for (x, b), row in hop1.items():
        row["reverse"] = int(page(b).tier(names.sets(x, ta)[0][:3]) <= 2)
    fam2 = [k for k, row in hop2.items() if row["state"] == "family"][:a.reverse_cap]
    if fx:
        nt.fetch_articles(fx, sorted({c for _b, c in fam2}), a.wiki_cache)
    for b, c in fam2:
        if page(c):
            hop2[(b, c)]["reverse"] = int(page(c).tier(names.sets(b, tb)[0][:3]) <= 2)

    # 4. chains
    cells, cells_b, proj, distinct = Counter(), Counter(), Counter(), defaultdict(lambda: (set(), set(), set()))
    nopage_a = 0.0
    for b in meas:
        if not ins[b] or not outs[b]:
            continue
        w = scale * len(G.inn[r1][b]) / len(ins[b]) * len(G.out[r2][b]) / len(outs[b])
        for x in ins[b]:
            if not page(x):
                nopage_a += w * len(outs[b])
                continue
            e1 = hop1[(x, b)]
            bad0 = {v.lower() for v in G.valid_answers(x, r1, r2)} | {x.lower(), b.lower()}
            for c in outs[b]:
                e2 = hop2[(b, c)]
                cell = (e1["state"], e2["state"])
                one = G.n_paths(x, c, r1, r2) == 1
                if (c, tc) not in lineage:
                    lineage[(c, tc)] = G.lineage(c, tc)
                nd = G.n_distractors(c, tc, bad0, lineage[(c, tc)])
                small = all(e["state"] != "family" or (e["family_size"] != "" and e["family_size"] <= a.max_candidates)
                            for e in (e1, e2))
                ok = one and nd >= 4 and small
                cells[cell] += 1
                if ok:
                    cells_b[cell] += 1
                    proj[cell] += w
                    for s, v in zip(distinct[cell], (x, b, c)):
                        s.add(v)
                chain_rows.append({"pair": label, "a": x, "b": b, "c": c, "state_1": cell[0], "state_2": cell[1],
                                   "one_path": int(one), "n_distractors": nd, "buildable": int(ok),
                                   "family_1": e1["family"], "family_1_size": e1["family_size"],
                                   "family_2": e2["family"], "family_2_size": e2["family_size"],
                                   "reverse_1": e1["reverse"], "reverse_2": e2["reverse"], "weight": round(w, 3)})

    # ------------------------------------------------------------------------------------------------ report
    say(f"\n=== {label}" + (f"   ({G.spec['about'][label]})" if label in G.spec.get("about", {}) else ""))
    say(f"bridges: {len(bridges):,} in the graph; {examined:,} examined, {len(meas):,} with a page "
        f"({100 * len(meas) / examined:.0f}%). Sources: {len(all_a):,} sampled, "
        f"{sum(1 for x in all_a if page(x)):,} with a page.")

    def rates(rows, key, tiers=False):
        n = len(rows)
        c = Counter((state_of(r[key]) if tiers else r[key]) for r in rows if r[key] != "")
        return "  ".join(f"{s} {100 * c[s] / max(1, n):5.1f}%" for s in STATES)

    for hop, rows, rel in ((1, list(hop1.values()), r1), (2, list(hop2.values()), r2)):
        say(f"hop {hop} ({rel}), {len(rows):,} edges:")
        say(f"    page state           {rates(rows, 'state')}")
        say(f"    chance (unlinked)    {rates([r for r in rows if r['floor_tier'] != ''], 'floor_tier', True)}")
        say(f"    VAGUE-Page rule, raw page {rates(rows, 'tier_page', True)}")
        fam = [r for r in rows if r["state"] == "family" and r["family_size"] != ""]
        if fam:
            sz = [r["family_size"] for r in fam]
            rv = [r["reverse"] for r in fam if r["reverse"] != ""]
            say(f"    family lists: median {statistics.median(sz):.0f} candidates, "
                f"{100 * sum(s <= a.max_candidates for s in sz) / len(sz):.0f}% within {a.max_candidates}"
                + (f"; reverse evidence on {100 * sum(rv) / len(rv):.0f}% of {len(rv)} checked" if rv else ""))
    n_all = sum(cells.values())
    say(f"\nmeasured chains with both pages: {n_all:,}   (buildable: one path, 4 distractors, family list within "
        f"{a.max_candidates})")
    say(f"{'hop 1 / hop 2':<16}" + "".join(f"{s:>26}" for s in STATES))
    say(f"{'':<16}" + "".join(f"{'sample  build   projected':>26}" for _ in STATES))
    for s1 in STATES:
        say(f"{s1:<16}" + "".join(f"{cells[(s1, s2)]:>10,}{cells_b[(s1, s2)]:>7,}{proj[(s1, s2)]:>9,.0f}" for s2 in STATES))
    say(f"projected chains lost to a missing page: bridge {scale * nopage_mass:,.0f}, source {nopage_a:,.0f}")
    # a family state means something only where linked targets get it clearly more often than unlinked ones
    weak = []
    for hop, rows in ((1, list(hop1.values())), (2, list(hop2.values()))):
        fl = [r for r in rows if r["floor_tier"] != ""]
        obs = sum(r["state"] == "family" for r in rows) / max(1, len(rows))
        ch = sum(r["floor_tier"] == 3 for r in fl) / max(1, len(fl))
        if obs < a.min_lift * max(ch, 0.002):
            weak.append(hop)
    short = [f"{c[0]}/{c[1]} ({proj[c]:,.0f} projected, {cells_b[c]} in sample)" for c in KEY_CELLS
             if proj[c] < a.target or cells_b[c] < a.min_seen]
    short += [f"family at hop {h} is under {a.min_lift:g} times its chance level" for h in weak]
    verdict = "GO" if not short else ("PARTIAL" if len(short) == 1 and short[0].startswith("family/family") else "NO-GO")
    say(f"gate ({a.target} buildable chains projected and {a.min_seen} seen, in each of the four cells without a "
        f"silent hop): {verdict}" + ("" if not short else "\n    short: " + "; ".join(short)))
    for c in KEY_CELLS:
        da, db, dc = distinct[c]
        say(f"    {c[0]}/{c[1]}: {len(da)} sources, {len(db)} bridges, {len(dc)} answers in the sample")
    if names.dropped:
        say("aliases dropped: " + "; ".join(f"{k} {v:,}" for k, v in names.dropped.most_common()))
    return {"pair": label, "verdict": verdict, "topic": G.spec.get("about", {}).get(label, "").split(":")[0],
            **{f"{c[0]}/{c[1]}": round(proj[c]) for c in KEY_CELLS},
            **{f"n {c[0]}/{c[1]}": cells_b[c] for c in KEY_CELLS}}


def load_spec(graph, work):
    spec = GRAPHS[graph]
    sj = os.path.join(work, "spec.json")            # a sampled graph (Wikidata) describes itself
    if os.path.exists(sj):
        spec = json.load(open(sj, encoding="utf-8"))
        spec["relations"] = {k: tuple(v) for k, v in spec["relations"].items()}
        spec["pairs"] = [tuple(p) for p in spec["pairs"]]
    return spec


def write_csv(path, rows):
    if rows:
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph", required=True, choices=sorted(GRAPHS))
    ap.add_argument("--work", required=True, help="directory written by prep_graphs.py")
    ap.add_argument("--stage", choices=["graph", "text", "all"], default="all")
    ap.add_argument("--out", default="", help="results directory (default: --work)")
    ap.add_argument("--pairs", default="", help='subset, e.g. "treats>presents,treats>localizes"')
    ap.add_argument("--bridges", type=int, default=400, help="bridges with a page, per relation pair")
    ap.add_argument("--in-per-bridge", type=int, default=5, help="edges A -> B measured per bridge (one page each)")
    ap.add_argument("--out-per-bridge", type=int, default=12, help="edges B -> C measured per bridge (same page)")
    ap.add_argument("--min-chars", type=int, default=3000, help="shorter page sources count as no page (VAGUE-Page's cut)")
    ap.add_argument("--max-candidates", type=int, default=64)
    ap.add_argument("--reverse-cap", type=int, default=600, help="answer pages fetched for reverse evidence, per pair")
    ap.add_argument("--target", type=int, default=200, help="buildable chains wanted per cell")
    ap.add_argument("--min-seen", type=int, default=30, help="buildable chains that must be seen in the sample, per cell")
    ap.add_argument("--min-lift", type=float, default=3.0, help="family rate must be this many times its chance rate")
    ap.add_argument("--wiki-cache", default="cache/wiki")
    ap.add_argument("--names-cache", default="cache/names")
    ap.add_argument("--offline", action="store_true", help="use the caches only; fetch nothing")
    ap.add_argument("--fake-wiki", default="", help="testing: answer Wikipedia queries from this fixture directory")
    ap.add_argument("--rps", type=float, default=4.0)
    ap.add_argument("--contact", default="", help="optional contact string for the Wikipedia User-Agent")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    spec = load_spec(a.graph, a.work)
    if spec.get("binomials"):
        os.environ["NT_ABBREV_BINOMIALS"] = "1"      # "Q. robur" names Quercus robur, as in VAGUE-Page's GloBI run
    out = a.out or a.work
    os.makedirs(out, exist_ok=True)
    G = Graph(a.work, spec)
    pairs = spec["pairs"]
    if a.pairs:
        want = [tuple(x.strip() for x in p.split(">")) for p in a.pairs.split(",")]
        bad = [p for p in want if len(p) != 2 or any(r not in spec["relations"] for r in p)]
        if bad:
            sys.exit(f"unknown pair(s) {bad}; relations are {sorted(spec['relations'])}")
        pairs = want
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    say(f"# chain census: {a.graph}   seed {a.seed}" + ("" if a.stage == "graph" else
        f"   up to {a.bridges:,} bridges per pair, {a.in_per_bridge} edges in and {a.out_per_bridge} out per bridge"))
    if a.stage in ("graph", "all"):
        rows = []
        graph_stage(G, pairs, random.Random(a.seed), rows, say)
        write_csv(os.path.join(out, "census_graph.csv"), rows)
    if a.stage in ("text", "all"):
        if a.fake_wiki:
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
            from fake_wiki import FakeFetcher
            fx = FakeFetcher(a.fake_wiki)
        else:
            fx = None if a.offline else nt.Fetcher(rps=a.rps, contact=a.contact)
        edge_rows, chain_rows, summary = [], [], []
        for k, pair in enumerate(pairs):
            s = text_stage(G, a, pair, random.Random(a.seed + 1 + k), fx, edge_rows, chain_rows, say)
            if s:
                summary.append(s)
        write_csv(os.path.join(out, "census_edges.csv"), edge_rows)
        write_csv(os.path.join(out, "census_chains.csv"), chain_rows)
        if summary:
            say(f"\n=== Summary: {a.graph} (projected buildable chains per cell)")
            say(f"{'pair':<38}" + "".join(f"{c[0][:3] + '/' + c[1][:3]:>10}" for c in KEY_CELLS) + "   gate")
            for s in summary:
                say(f"{s['pair']:<38}" + "".join(f"{s[c[0] + '/' + c[1]]:>10,}" for c in KEY_CELLS) + f"   {s['verdict']}")
            topics = sorted({s["topic"] for s in summary if s["topic"]})
            if topics:
                say(f"\n=== By topic: buildable chains seen in the sample")
                say(f"{'topic':<14}{'chains':>7}" + "".join(f"{c[0][:3] + '/' + c[1][:3]:>10}" for c in KEY_CELLS))
                for t in topics + ["all"]:
                    ss = [s for s in summary if t == "all" or s["topic"] == t]
                    say(f"{t:<14}{len(ss):>7}" + "".join(f"{sum(s['n ' + c[0] + '/' + c[1]] for s in ss):>10,}" for c in KEY_CELLS))
        if fx:
            say(f"network: {fx.report()}")
    with open(os.path.join(out, "census.txt" if a.stage != "graph" else "census_graph.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
