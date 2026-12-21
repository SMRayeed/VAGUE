"""Shared pieces for the extended-version analyses (coverage_depth.py, handoff.py, family_link.py, prior_combo.py).

Builds the family-only edges exactly as recover.py and candidate_check.py do, so every number here is on the same
410 edges as the paper's hand-off section.
"""
import argparse
import csv
import glob
import json
import os
import random
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import name_tiers as nt
    from candidate_check import clean_wikitext, expand, ngram_index, read_full_partners, toks, wiki_title
except ImportError as e:
    sys.exit(f"name_tiers.py and candidate_check.py have to sit beside this script: {e}")

csv.field_size_limit(min(2**31 - 1, sys.maxsize))


def add_args(ap):
    ap.add_argument("--scored", default="me_bal_union.csv")
    ap.add_argument("--edges", nargs="+", default=["pkg_ind_d2d.csv", "pkg_con_d2dis.csv", "pkg_off_d2dis.csv"])
    ap.add_argument("--col-source", default="x_name"); ap.add_argument("--col-target", default="y_name"); ap.add_argument("--col-relation", default="display_relation")
    ap.add_argument("--ancestors", default="mondo_child_parent.csv")
    ap.add_argument("--wiki-cache", default="wiki_cache")
    ap.add_argument("--extra-text", nargs="*", default=["pubmed_cache"])
    ap.add_argument("--pubmed-cache", default="pubmed_pairs.jsonl")
    ap.add_argument("--expand-depth", type=int, default=2)
    ap.add_argument("--max-candidates", type=int, default=64)
    ap.add_argument("--max-set", type=int, default=64)
    ap.add_argument("--max-fams", type=int, default=10)
    ap.add_argument("--out", default="")
    return ap


class World:
    def __init__(self, a):
        for p in (a.scored, a.ancestors):
            if not os.path.exists(p):
                sys.exit(f"missing: {p} (run from work/, after run_all.sh)")
        self.a = a
        self.anc = nt.load_ancestors(a.ancestors, "", False)
        self.children = defaultdict(set)
        for ch, ps in self.anc.items():
            for p in ps:
                self.children[p].add(ch)
        self.partners = read_full_partners(a.edges, a.col_source, a.col_target, a.col_relation)
        self._text, self._members, self._lows = {}, {}, {}
        self.pm = {}
        if os.path.exists(a.pubmed_cache):
            for line in open(a.pubmed_cache, encoding="utf-8"):
                try:
                    d = json.loads(line); self.pm[d["q"]] = d["n"]
                except (ValueError, KeyError):
                    pass

    # ------------------------------------------------------------------ text
    def text(self, src, extra):
        k = (src, bool(extra))
        if k not in self._text:
            parts = []
            t = nt.read_article(self.a.wiki_cache, src)
            if t:
                parts.append(t)
            if extra:
                for d in self.a.extra_text:
                    for p in sorted(glob.glob(os.path.join(d, nt._safe(src) + "*.txt"))):
                        parts.append(open(p, encoding="utf-8", errors="replace").read())
            self._text[k] = "\n\n".join(parts) if parts else None
        return self._text[k]

    # ------------------------------------------------------------- ontology
    def ancestors(self, tgt, depth):
        return [x["scientific"] for x in nt.climb(tgt, self.anc, depth)]

    def members(self, fam, depth=None):
        d = self.a.expand_depth if depth is None else depth
        if (fam, d) not in self._members:
            self._members[(fam, d)] = frozenset(expand(fam, self.children, d))
        return self._members[(fam, d)]

    def holds(self, fam, it, depth=None):
        if (fam, depth) not in self._lows:
            self._lows[(fam, depth)] = frozenset(c.lower() for c in sorted(self.members(fam, depth))[:self.a.max_candidates])
        low = self._lows[(fam, depth)]
        return it["tgt"].lower() in low, bool(self.partners[(it["rel"], it["src"])] & low)

    def pop(self, cand):
        return self.pm.get(f'"{wiki_title(cand).replace(chr(34), "")}"[tiab]')

    # ---------------------------------------------------------------- edges
    def items(self, depth=None):
        """Family-only edges whose page names an ancestor within `depth` levels; oracle list = narrowest such family."""
        depth = self.a.expand_depth if depth is None else depth
        out = []
        for r in csv.DictReader(open(self.a.scored, encoding="utf-8")):
            if str(r.get("tier", "")).strip() != "3":
                continue
            src, tgt, rel = r["source"], r["target"], r["relation"]
            text = self.text(src, True)
            if text is None:
                continue
            matched = [x for x in self.ancestors(tgt, depth) if x and not nt.too_generic(x) and nt.mentions(text, x)]
            if not matched:
                continue
            fam = min(matched, key=lambda x: (len(self.members(x, depth)), x))
            full = sorted(self.members(fam, depth))
            if len(full[:self.a.max_candidates]) < 2:
                continue
            out.append({"src": src, "tgt": tgt, "rel": rel, "fam": fam, "matched": matched, "full": full, "oracle": full[:self.a.max_candidates]})
        return out

    def categories(self):
        cats = [p for p, cs in self.children.items() if len(cs) >= 2 and not nt.too_generic(p)]
        return cats, {p: tuple(toks(p)) for p in cats}, {p: len(self.members(p)) for p in cats}

    def string_families(self, items, extra=False):
        """Every ontology category the page names, by word match, in the order of first mention. Usable = at most max-set members."""
        cats, cat_toks, cat_size = self.categories()
        max_n = min(8, max((len(t) for t in cat_toks.values()), default=1))
        memo = {}
        for it in items:
            if it["src"] not in memo:
                text = self.text(it["src"], extra) or ""
                clean = clean_wikitext(text)
                grams = ngram_index(clean, max_n)
                low = clean.lower()
                found = [p for p in cats if cat_toks[p] in grams]
                pos = {}
                for p in found:
                    m = re.search(r"\b" + r"\W+".join(map(re.escape, cat_toks[p])) + r"s?\b", low)
                    pos[p] = m.start() if m else len(low)
                found.sort(key=lambda p: (pos[p], p))
                memo[it["src"]] = (found, [p for p in found if cat_size[p] <= self.a.max_set])
            it["found_string"], it["fams_string"] = memo[it["src"]]
        return items


def key_of(it):
    return (it["src"], it["tgt"], it["rel"])


def read_picks(path):
    out = {}
    if path and os.path.exists(path):
        for r in csv.DictReader(open(path, encoding="utf-8")):
            out[(r["source"], r["target"], r["relation"])] = r
    return out


def boot_ci(vals, n=2000, seed=7):
    """Mean of 0/1 (or real) values with a 95% bootstrap interval over edges, in percent."""
    if not vals:
        return (float("nan"),) * 3
    rng, m, k = random.Random(seed), [], len(vals)
    for _ in range(n):
        m.append(sum(vals[rng.randrange(k)] for _ in range(k)) / k)
    m.sort()
    return 100 * sum(vals) / k, 100 * m[int(0.025 * (n - 1))], 100 * m[int(0.975 * (n - 1))]


def pct(t):
    return f"{t[0]:5.1f} [{t[1]:4.1f}, {t[2]:4.1f}]"


class Out:
    def __init__(self, path):
        self.path, self.lines = path, []

    def __call__(self, s=""):
        print(s); self.lines.append(s)

    def close(self):
        if self.path:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            open(self.path, "w", encoding="utf-8").write("\n".join(self.lines) + "\n")
            print(f"\nwritten to {self.path}")
