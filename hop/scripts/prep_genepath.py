#!/usr/bin/env python3
"""Gene pathway domain from PrimeKG, in the layout chain_census.py reads.

    python3 prep_genepath.py --kg kg.csv --reactome-names ReactomePathways.txt \\
        --reactome-relations ReactomePathwaysRelation.txt --go go-basic.obo [--hgnc hgnc_complete_set.txt] --out work/genepath

Chains: drug -targets-> protein -in pathway-> Reactome pathway, and drug -targets-> protein -in process-> GO
biological process. Families: a pathway's parent pathways (Reactome), a process's is_a parents (GO), and a gene's
HGNC gene groups when --hgnc is given (the bridge's family: "Receptor tyrosine kinases"). Parents with more than
--max-descendants descendants are dropped, as in the other domains. Gene names are PrimeKG's symbols; the HGNC
approved name is their synonym, so a page that writes "epidermal growth factor receptor" names EGFR.
Standard library only.
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict, deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import obo  # noqa: E402

csv.field_size_limit(min(2**31 - 1, sys.maxsize))


def capped(rows, max_desc):
    """Drop parents with more than max_desc descendants. rows: {(child, parent)}."""
    kids = defaultdict(set)
    for c, p in rows:
        kids[p].add(c)
    count = {}
    for p in kids:
        seen, q = set(), deque(kids[p])
        while q:
            n = q.popleft()
            if n not in seen:
                seen.add(n)
                q.extend(kids.get(n, ()))
        count[p] = len(seen)
    return sorted((c, p) for c, p in rows if count.get(p, 0) <= max_desc), sum(1 for c, p in rows if count.get(p, 0) > max_desc)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kg", required=True)
    ap.add_argument("--reactome-names", required=True)
    ap.add_argument("--reactome-relations", required=True)
    ap.add_argument("--go", required=True)
    ap.add_argument("--hgnc", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-descendants", type=int, default=400)
    a = ap.parse_args()
    edges, nodes = set(), defaultdict(set)
    pw_id, go_id = {}, {}
    with open(a.kg, newline="", encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh):
            rel, disp = r["relation"].strip(), r["display_relation"].strip()
            xt, yt, xn, yn = r["x_type"].strip(), r["y_type"].strip(), r["x_name"].strip(), r["y_name"].strip()
            if not xn or not yn:
                continue
            if rel == "drug_protein" and disp == "target" and xt == "drug" and yt == "gene/protein":
                edges.add((xn, yn, "targets"))
                nodes["drug"].add(xn)
                nodes["gene"].add(yn)
            elif rel == "pathway_protein" and {xt, yt} == {"pathway", "gene/protein"}:
                g, p, pid = (yn, xn, r["x_id"]) if xt == "pathway" else (xn, yn, r["y_id"])
                edges.add((g, p, "in pathway"))
                nodes["pathway"].add(p)
                pw_id[pid.strip()] = p
            elif rel == "bioprocess_protein" and {xt, yt} == {"biological_process", "gene/protein"}:
                g, p, pid = (yn, xn, r["x_id"]) if xt == "biological_process" else (xn, yn, r["y_id"])
                edges.add((g, p, "in process"))
                nodes["process"].add(p)
                k = obo.pad_id(pid, "GO")
                if k:
                    go_id[k] = p
    if not any(r == "targets" for *_x, r in edges):
        sys.exit("no drug -> target edges found in the PrimeKG file")
    # Reactome: names of human pathways, and the parent -> child file
    rname = {}
    with open(a.reactome_names, encoding="utf-8") as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) >= 3 and f[2] == "Homo sapiens":
                rname[f[0]] = f[1]
    by_name = {v.lower(): k for k, v in rname.items()}
    graph_name = {k: pw_id.get(k) or rname[k] for k in rname}
    for pid, p in pw_id.items():                       # PrimeKG ids that are not Reactome stable ids: match by name
        if pid not in rname and p.lower() in by_name:
            graph_name[by_name[p.lower()]] = p
    prow = set()
    with open(a.reactome_relations, encoding="utf-8") as fh:
        for line in fh:
            f = line.split()
            if len(f) == 2 and f[0] in graph_name and f[1] in graph_name:
                prow.add((graph_name[f[1]], graph_name[f[0]]))    # (child, parent)
    prow, pdrop = capped(prow, a.max_descendants)
    terms, version = obo.parse_obo(a.go, "GO")
    grow, gsyn, gstats = obo.build(terms, go_id, a.max_descendants)
    hier = {"pathway": (prow, {}), "process": (grow, gsyn)}
    gene_syn = {}
    if a.hgnc and os.path.exists(a.hgnc):
        grp = set()
        with open(a.hgnc, newline="", encoding="utf-8", errors="replace") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                sym = (r.get("symbol") or "").strip()
                if sym not in nodes["gene"]:
                    continue
                nm = (r.get("name") or "").strip()
                if nm and len(nm) >= 4:
                    gene_syn[sym] = [nm]
                for gname in (r.get("gene_group") or "").strip('"').split("|"):
                    if gname.strip():
                        grp.add((sym, gname.strip()))
        grp, gdrop = capped(grp, a.max_descendants)
        hier["gene"] = (grp, gene_syn)
        print(f"  HGNC: {len({c for c, _ in grp}):,} genes with a gene group ({gdrop:,} rows under too broad groups dropped)")
    else:
        print("  no HGNC file: genes have no family, so the first hop is never family-only")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "edges.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "target", "relation"])
        w.writerows(sorted(edges))
    with open(os.path.join(a.out, "nodes.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "type"])
        for t in sorted(nodes):
            w.writerows((n, t) for n in sorted(nodes[t]))
    for typ, (rows, syn) in hier.items():
        with open(os.path.join(a.out, f"parents_{typ}.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["child", "parent"])
            w.writerows(sorted(rows))
        if syn:
            json.dump(syn, open(os.path.join(a.out, f"synonyms_{typ}.json"), "w", encoding="utf-8"))
    json.dump({"relations": {"targets": ["drug", "gene"], "in pathway": ["gene", "pathway"], "in process": ["gene", "process"]},
               "pairs": [["targets", "in pathway"], ["targets", "in process"]], "depth": 2,
               "about": {"targets -> in pathway": "gene pathways: drug -> protein -> pathway",
                         "targets -> in process": "gene pathways: drug -> protein -> biological process"}},
              open(os.path.join(a.out, "spec.json"), "w", encoding="utf-8"), indent=1)
    n = lambda r: sum(1 for *_x, x in edges if x == r)   # noqa: E731
    print(f"genepath: {len(nodes['drug']):,} drugs, {len(nodes['gene']):,} genes, {len(nodes['pathway']):,} pathways, "
          f"{len(nodes['process']):,} processes; {n('targets'):,} target, {n('in pathway'):,} pathway and {n('in process'):,} "
          f"process edges; {len(prow):,} pathway family rows ({pdrop:,} under too broad parents dropped); GO {version}: "
          f"{len(grow):,} process family rows")


if __name__ == "__main__":
    main()
