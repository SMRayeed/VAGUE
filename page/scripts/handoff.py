#!/usr/bin/env python3
"""Where the ontology hand-off fails: every way of finding the family on the page, on the same 410 family-only edges.

    cd work && python3 ../scripts/handoff.py --picks picks_*.csv family_picks_*.csv \\
        --links families_sapbert.jsonl --out ../results/handoff.txt

Ways of finding the family (each row of the tables):
    string, every family        every category the page names by word match, lists merged (the paper's "page" row)
    string, page and abstracts  the same four when the PubMed abstracts are read as well as the Wikipedia page
    string, first mentioned     the first such category
    string + <model>, first 10  a model picks among the first ten (the paper's "llm" row; family_picks_<model>.csv)
    string + <model>, all       a model picks among all of them, in rounds (picks_string_all_<model>.csv)
    SapBERT ...                 the same four with the categories an embedding linker finds (families_sapbert.jsonl)

For each: how often the chosen list holds the answer, why it does not when it does not, and the end-to-end rate
when the most studied member of the list is taken as the answer (the paper's best picker).

--fetch-counts (login node) asks PubMed for the record counts of list members that are not cached yet.
No model is run here.
"""
import argparse
import glob
import json
import os
import re
import statistics
import sys
import time
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import name_tiers as nt                                                         # noqa: E402
from ext_common import World, add_args, boot_ci, pct, key_of, read_picks, Out, wiki_title   # noqa: E402
from family_link import attach_families                                         # noqa: E402

REASONS = ("list holds the answer",
           "right family shown, another chosen",
           "right family found, not among those shown",
           "an ancestor is chosen from, answer outside its list",
           "ancestor found, too broad to expand",
           "ancestor named only in the PubMed text",
           "families found, none an ancestor of the answer",
           "no family found")


def classify(w, it, pick, shown, all_anc):
    """One reason per edge for a method that ends in a single family."""
    fams, found = it["fams"], it["found"]
    H = [f for f in fams if w.holds(f, it)[0]]
    if pick is not None and w.holds(pick, it)[0]:
        return 0
    if H and set(H) & set(shown):
        return 1
    if H:
        return 2
    if set(fams) & all_anc:
        return 3
    if set(found) & all_anc:
        return 4
    if not it["anc_on_page"]:
        return 5
    return 6 if fams else 7


def main():
    ap = add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--picks", nargs="*", default=[], help="picks_<families>_<style>_<model>.csv and family_picks_<model>.csv")
    ap.add_argument("--links", default="", help="families_sapbert.jsonl")
    ap.add_argument("--tau", type=float, default=0.90)
    ap.add_argument("--taus", default="0.80,0.85,0.90,0.95,1.0")
    ap.add_argument("--fetch-counts", action="store_true")
    ap.add_argument("--contact", default=""); ap.add_argument("--api-key", default=os.environ.get("NCBI_API_KEY", ""))
    ap.add_argument("--csv", default="")
    a = ap.parse_args()
    w, say = World(a), Out(a.out)
    base = w.items()
    n = len(base)
    for it in base:
        it["all_anc"] = set(w.ancestors(it["tgt"], 12))
        wiki = w.text(it["src"], False) or ""
        it["anc_wiki"] = any(nt.mentions(wiki, x) for x in it["matched"])
    say(f"{n} family-only edges (an ancestor of the answer within {a.expand_depth} levels is named in the drug's text; lists capped at {a.max_candidates})")
    say(f"  the ancestor is named on the Wikipedia page itself for {sum(it['anc_wiki'] for it in base)}; for the rest only in the PubMed abstracts")

    picks_files = sorted({f for p in a.picks for f in glob.glob(p)})
    sources = [("string", "string", a.tau), ("string, page and abstracts", "string_all", a.tau)]
    if a.links and os.path.exists(a.links):
        sources.append(("SapBERT", a.links, a.tau))
    kinds = {"string": "string", "string, page and abstracts": "stringall", "SapBERT": "sapbert"}
    methods = []          # (name, family source, chooser(it) -> (pick or None, shown, list or None))
    snapshot = {}
    for label, src, tau in sources:
        attach_families(w, base, src, tau)
        snapshot[label] = {key_of(it): (list(it["found"]), list(it["fams"])) for it in base}

        def union(it, label=label):
            u = set()
            for f in snapshot[label][key_of(it)][1]:
                u |= w.members(f)
            return None, [], (sorted(u) if 0 < len(u) <= a.max_set else None), len(u)
        def first(it, label=label):
            f = snapshot[label][key_of(it)][1]
            return (f[0] if f else None), f[:1], None, 0
        methods.append((f"{label}, every family", label, union, "union"))
        methods.append((f"{label}, first mentioned", label, first, "single"))
        for pf in picks_files:
            b = os.path.basename(pf)
            m = re.match(r"picks_(string|stringall|sapbert)_(capped|all)_(.+)\.csv$", b)
            if m:
                fam_kind, style, model = m.group(1), m.group(2), m.group(3)
            elif b.startswith("family_picks_"):
                fam_kind, style, model = "string", "capped", b[len("family_picks_"):-4]
            else:
                continue
            if fam_kind != kinds[label]:
                continue
            pk = read_picks(pf)
            def chooser(it, pk=pk):
                r = pk.get(key_of(it))
                if not r:
                    return None, [], None, 0
                return r["pick"], json.loads(r["shown"]), None, 0
            methods.append((f"{label} + {model}, {'first 10' if style == 'capped' else 'all'}", label, chooser, "single"))

    # ------------------------------------------------------------ evaluate
    need = set()
    results = []
    for name, label, choose, kind in methods:
        rows = []
        for it in base:
            it["found"], it["fams"] = snapshot[label][key_of(it)]
            it["anc_on_page"] = it["anc_wiki"] or label == "string, page and abstracts"
            pick, shown, lst, usize = choose(it)
            if kind == "single":
                lst = sorted(w.members(pick))[:a.max_candidates] if pick else None
                reason = classify(w, it, pick, shown, it["all_anc"])
            else:
                low = {c.lower() for c in lst} if lst else set()
                reason = (0 if it["tgt"].lower() in low else 8 if usize > a.max_set else 9 if lst else 7)
            low = {c.lower() for c in lst} if lst else set()
            truth = w.partners[(it["rel"], it["src"])]
            need.update(lst or [])
            rows.append({"it": it, "list": lst, "holds": int(it["tgt"].lower() in low), "holds_any": int(bool(truth & low)), "reason": reason, "pick": pick})
        results.append((name, kind, rows))

    missing = sorted(c for c in need if w.pop(c) is None)
    if missing and a.fetch_counts:
        from second_corpus import RawFetcher, EUTILS
        rps = 8.0 if a.api_key else 2.5
        fx = RawFetcher(rps=rps, contact=a.contact)
        key = f"&api_key={a.api_key}" if a.api_key else ""
        print(f"fetching {len(missing):,} PubMed counts, about {len(missing) / rps / 60:.0f} min", file=sys.stderr)
        with open(a.pubmed_cache, "a", encoding="utf-8") as fh:
            for i, c in enumerate(missing):
                q = f'"{wiki_title(c).replace(chr(34), "")}"[tiab]'
                body = fx.get(f"{EUTILS}/esearch.fcgi?db=pubmed&rettype=count&retmode=json&term={urllib.parse.quote(q)}{key}")
                try:
                    cnt = int(json.loads(body)["esearchresult"]["count"])
                except (ValueError, KeyError, TypeError):
                    continue
                w.pm[q] = cnt
                fh.write(json.dumps({"q": q, "n": cnt}) + "\n")
                if (i + 1) % 100 == 0:
                    fh.flush(); print(f"    {i + 1:,}/{len(missing):,}", file=sys.stderr, flush=True)
        missing = sorted(c for c in need if w.pop(c) is None)

    say("\n=== 1. Does the chosen list hold the answer, and what does the most studied member give end to end (% of all edges, 95% interval)")
    say(f"{'way of finding the family':60s} {'a list':>7s} {'median':>7s} {'holds sampled answer':>22s} {'any true answer':>20s} {'end to end':>20s}")
    table = []
    for name, kind, rows in results:
        have = [r for r in rows if r["list"]]
        e2e = []
        for r in rows:
            ok = 0
            if r["list"]:
                best = max(r["list"], key=lambda c: (w.pop(c) or 0, c))
                ok = int((w.pop(best) or 0) > 0 and best.lower() in w.partners[(r["it"]["rel"], r["it"]["src"])])
            e2e.append(ok)
        med = statistics.median([len(r["list"]) for r in have]) if have else 0
        h, ha, e = boot_ci([r["holds"] for r in rows]), boot_ci([r["holds_any"] for r in rows]), boot_ci(e2e)
        say(f"{name:60s} {len(have):7d} {med:7.0f} {pct(h):>22s} {pct(ha):>20s} {pct(e):>20s}")
        table.append({"method": name, "lists": len(have), "median": med, "holds": round(h[0], 2), "holds_any": round(ha[0], 2), "end_to_end": round(e[0], 2)})
    say("  end to end: the most studied member of the list (PubMed record count) is taken as the answer; right if it is any true answer")
    if missing:
        say(f"  {len(missing):,} list members have no cached PubMed count and count as zero here; fetch them on a login node: bash page_ext.sh counts")

    say("\n=== 2. Why the chosen list does not hold the answer (% of all edges; 'shown' = the families the chooser saw, one for first mentioned)")
    for name, kind, rows in results:
        say(f"\n  {name}")
        cnt = {}
        for r in rows:
            cnt[r["reason"]] = cnt.get(r["reason"], 0) + 1
        labels = dict(enumerate(REASONS)); labels[8] = "merged list too long to use"; labels[9] = "a list, without the answer"
        for k in sorted(cnt):
            say(f"    {labels[k]:54s} {cnt[k]:4d}  {100 * cnt[k] / n:5.1f}%")
        for t in table:
            if t["method"] == name:
                t.update({labels[k]: cnt.get(k, 0) for k in labels})

    sub = [it for it in base if it["anc_wiki"]]
    subk = {key_of(it) for it in sub}
    say(f"\n=== 2b. The same, on the {len(sub)} edges where the Wikipedia page itself names the family (% of those edges)")
    say("  page-only methods cannot reach the other edges, so this is the fair base for them")
    say(f"{'way of finding the family':60s} {'holds sampled answer':>22s} {'any true answer':>20s} {'end to end':>20s}")
    for name, kind, rows in results:
        rs = [r for r in rows if key_of(r["it"]) in subk]
        e2e = []
        for r in rs:
            ok = 0
            if r["list"]:
                best = max(r["list"], key=lambda c: (w.pop(c) or 0, c))
                ok = int((w.pop(best) or 0) > 0 and best.lower() in w.partners[(r["it"]["rel"], r["it"]["src"])])
            e2e.append(ok)
        say(f"{name:60s} {pct(boot_ci([r['holds'] for r in rs])):>22s} {pct(boot_ci([r['holds_any'] for r in rs])):>20s} {pct(boot_ci(e2e)):>20s}")
    rest = [it for it in base if not it["anc_wiki"]]
    restk = {key_of(it) for it in rest}
    say(f"\n  on the other {len(rest)} edges (family named only in the abstracts), list holds the sampled answer:")
    for name, kind, rows in results:
        rs = [r for r in rows if key_of(r["it"]) in restk]
        say(f"    {name:60s} {sum(r['holds'] for r in rs):4d} of {len(rs)}  ({100 * sum(r['holds'] for r in rs) / max(1, len(rs)):.1f}%)")

    say("\n=== 3. Ceiling: is a family that holds the answer among those found at all (% of all edges)")
    say(f"{'families from':28s} {'found per page (median)':>24s} {'usable':>7s} {'some usable family holds the answer':>37s} {'among the first 10':>19s}")
    def ceiling(label, src, tau):
        attach_families(w, base, src, tau)
        anyh = [int(any(w.holds(f, it)[0] for f in it["fams"])) for it in base]
        top = [int(any(w.holds(f, it)[0] for f in it["fams"][:a.max_fams])) for it in base]
        say(f"{label:28s} {statistics.median([len(it['found']) for it in base]):24.0f} {statistics.median([len(it['fams']) for it in base]):7.0f} {pct(boot_ci(anyh)):>37s} {pct(boot_ci(top)):>19s}")
    ceiling("string match, page", "string", a.tau)
    ceiling("string match, page+abstracts", "string_all", a.tau)
    if a.links and os.path.exists(a.links):
        for t in [float(x) for x in a.taus.split(",")]:
            ceiling(f"SapBERT, cosine >= {t:.2f}", a.links, t)
    if a.csv:
        import csv
        keys = sorted({k for t in table for k in t}, key=lambda k: (k != "method", k))
        with open(a.csv, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); wr.writerows(table)
    say.close()


if __name__ == "__main__":
    main()
