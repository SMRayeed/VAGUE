#!/usr/bin/env python3
"""Put each graph into the one layout chain_census.py reads:

    <out>/edges.csv             source,target,relation     (entity names)
    <out>/nodes.csv             name,type                  (graph entities per type)
    <out>/parents_<type>.csv    child,parent               (directed; broad parents dropped)
    <out>/synonyms_<type>.json  {name: [exact synonyms]}   (from the ontology, when it has them)

    python3 prep_graphs.py primekg  --kg kg.csv --mondo mondo.obo --hpo hp.obo --out work/primekg
    python3 prep_graphs.py hetionet --edges hetionet-v1.0-edges.sif.gz --nodes hetionet-v1.0-nodes.tsv \\
        --doid doid.obo --uberon uberon-basic.obo --mesh-trees tree-numbers.tsv --out work/hetionet
    python3 prep_graphs.py globi    --edges globi_edges.csv --taxonomy globi_child_parent.csv --out work/globi

PrimeKG is streamed (8.1M rows, a minute or two). The GloBI inputs are the two files VAGUE-Page's globi_prep.py writes.
Standard library only.
"""
import argparse
import csv
import gzip
import io
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import obo  # noqa: E402

csv.field_size_limit(min(2**31 - 1, sys.maxsize))


def write_out(out, edges, nodes, hier):
    """edges: {(s, t, rel)}; nodes: {type: {names}}; hier: {type: (rows, synonyms, stats)}."""
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "edges.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "target", "relation"])
        w.writerows(sorted(edges))
    with open(os.path.join(out, "nodes.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "type"])
        for t in sorted(nodes):
            w.writerows((n, t) for n in sorted(nodes[t]))
    for typ, (rows, syn, stats) in hier.items():
        with open(os.path.join(out, f"parents_{typ}.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["child", "parent"])
            w.writerows(rows)
        with open(os.path.join(out, f"synonyms_{typ}.json"), "w", encoding="utf-8") as fh:
            json.dump(syn, fh)
        with_parent = {c for c, _ in rows}
        have = sum(1 for n in nodes.get(typ, ()) if n in with_parent)
        print(f"  parents_{typ}.csv: {len(rows):,} child-parent rows; {have:,} of {len(nodes.get(typ, ())):,} "
              f"{typ} nodes have a parent; {len(syn):,} names with synonyms"
              + (f"; {stats['pairs_dropped_broad']:,} rows dropped for a parent that is too broad" if stats else ""))
    by = Counter(r for _s, _t, r in edges)
    print(f"  edges.csv: {len(edges):,} edges")
    for r, n in by.most_common():
        srcs = len({s for s, _t, rr in edges if rr == r})
        tgts = len({t for _s, t, rr in edges if rr == r})
        print(f"    {r:<20} {n:>9,} edges  {srcs:>7,} sources  {tgts:>7,} targets")


# --------------------------------------------------------------------------------------------------- PrimeKG
DRUG_DISEASE = {"indication", "contraindication"}


def primekg(a):
    edges, nodes = set(), defaultdict(set)
    ids = {"disease": {}, "phenotype": {}}
    seen_rel = Counter()
    with open(a.kg, newline="", encoding="utf-8", errors="replace") as fh:
        rd = csv.DictReader(fh)
        need = ["relation", "display_relation", "x_id", "x_type", "x_name", "x_source", "y_id", "y_type", "y_name"]
        miss = [c for c in need if c not in (rd.fieldnames or [])]
        if miss:
            sys.exit(f"{a.kg} lacks columns {miss}; it has {rd.fieldnames}")
        for r in rd:
            rel, disp = r["relation"].strip(), r["display_relation"].strip()
            xt, yt = r["x_type"].strip(), r["y_type"].strip()
            if "phenotype" in rel or "phenotype" in yt:
                seen_rel[(rel, disp, xt, yt)] += 1
            xn, yn = r["x_name"].strip(), r["y_name"].strip()
            if not xn or not yn:
                continue
            if xt == "drug" and yt == "disease" and disp in DRUG_DISEASE:
                edges.add((xn, yn, disp))
                nodes["drug"].add(xn)
                nodes["disease"].add(yn)
                if disp == "indication":          # the same fact read from the disease's side
                    edges.add((yn, xn, "treated with"))
            elif xt == "disease" and "phenotype" in yt and (rel == "disease_phenotype_positive" or disp == "phenotype present"):
                edges.add((xn, yn, "phenotype present"))
                nodes["disease"].add(xn)
                nodes["phenotype"].add(yn)
                k = obo.pad_id(r["y_id"], "HP")
                if k:
                    ids["phenotype"].setdefault(k, yn)
            if xt == "disease":
                k = obo.pad_id(r["x_id"], "MONDO")
                if k:
                    ids["disease"].setdefault(k, xn)
            if yt == "disease":
                k = obo.pad_id(r["y_id"], "MONDO")
                if k:
                    ids["disease"].setdefault(k, yn)
    if not any(rel == "phenotype present" for _s, _t, rel in edges):
        print("no disease -> phenotype edges matched. Rows that mention phenotypes in this file:", file=sys.stderr)
        for k, n in seen_rel.most_common(12):
            print(f"  {n:>9,}  relation={k[0]!r} display_relation={k[1]!r} x_type={k[2]!r} y_type={k[3]!r}", file=sys.stderr)
        sys.exit("fix the test in primekg() in prep_graphs.py to match one of these")
    hier = {}
    for typ, path, prefix in (("disease", a.mondo, "MONDO"), ("phenotype", a.hpo, "HP")):
        terms, version = obo.parse_obo(path, prefix)
        rows, syn, stats = obo.build(terms, ids[typ], a.max_descendants)
        print(f"  {os.path.basename(path)} {version}: {stats['terms']:,} terms; {stats['graph_ids_in_ontology']:,} of "
              f"{stats['graph_ids']:,} PrimeKG {typ} ids found in it")
        hier[typ] = (rows, syn, stats)
    if a.chebi:
        # Drug classes from ChEBI's is_a tree ("statin", "penicillin"). Its role links are left out: in this
        # file they attach roles such as "anti-HIV agent" to unrelated drugs. No DrugBank ids, so match by name.
        terms, version = obo.parse_obo(a.chebi, "CHEBI")
        by_name = {}
        for i, v in terms.items():
            for n in [v["name"]] + v["syn"]:
                by_name.setdefault(n.lower(), i)
        ids = {}
        for d in nodes["drug"]:
            i = by_name.get(d.lower())
            if i:
                ids.setdefault(i, d)
        rows, syn, stats = obo.build(terms, ids, a.max_descendants)
        print(f"  {os.path.basename(a.chebi)} {version}: {stats['terms']:,} terms; {len(ids):,} of "
              f"{len(nodes['drug']):,} PrimeKG drugs matched by name")
        hier["drug"] = (rows, syn, stats)
    write_out(a.out, edges, nodes, hier)


# -------------------------------------------------------------------------------------------------- Hetionet
HET = {"CtD": "treats", "CpD": "palliates", "DpS": "presents", "DlA": "localizes"}
HET_TYPE = {"Compound": "compound", "Disease": "disease", "Symptom": "symptom", "Anatomy": "anatomy"}


def hetionet(a):
    names, kinds = {}, {}
    with open(a.nodes, encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh):
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3 and not (i == 0 and p[0] == "id"):
                names[p[0]], kinds[p[0]] = p[1], p[2]
    edges, nodes = set(), defaultdict(set)
    ids = {"disease": {}, "symptom": {}, "anatomy": {}}
    opener = (lambda p: io.TextIOWrapper(gzip.open(p, "rb"), encoding="utf-8")) if a.edges.endswith(".gz") else open
    with opener(a.edges) as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 3 or p[1] not in HET:
                continue
            s, t = names.get(p[0]), names.get(p[2])
            if not s or not t:
                continue
            edges.add((s, t, HET[p[1]]))
            for i in (p[0], p[2]):
                typ = HET_TYPE.get(kinds.get(i, ""))
                if typ:
                    nodes[typ].add(names[i])
                    if typ in ids:
                        ids[typ].setdefault(i.split("::", 1)[1], names[i])
    hier = {}
    terms, version = obo.parse_obo(a.doid, "DOID")
    hier["disease"] = obo.build(terms, ids["disease"], a.max_descendants)
    print(f"  doid.obo {version}: {len(terms):,} terms; {hier['disease'][2]['graph_ids_in_ontology']:,} of "
          f"{len(ids['disease']):,} Hetionet disease ids found in it")
    terms, version = obo.parse_obo(a.uberon, "UBERON", part_of=True)
    hier["anatomy"] = obo.build(terms, ids["anatomy"], a.max_descendants)
    print(f"  uberon {version}: {len(terms):,} terms; {hier['anatomy'][2]['graph_ids_in_ontology']:,} of "
          f"{len(ids['anatomy']):,} Hetionet anatomy ids found in it")
    terms = obo.parse_mesh_trees(a.mesh_trees)
    hier["symptom"] = obo.build(terms, ids["symptom"], a.max_descendants)
    print(f"  MeSH trees: {len(terms):,} terms; {hier['symptom'][2]['graph_ids_in_ontology']:,} of "
          f"{len(ids['symptom']):,} Hetionet symptom ids found in them")
    write_out(a.out, edges, nodes, hier)


# ----------------------------------------------------------------------------------------------------- GloBI
def globi(a):
    edges, nodes = set(), defaultdict(set)
    with open(a.edges, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            s, t, rel = r["source"].strip(), r["target"].strip(), r["relation"].strip()
            if s and t and rel and s != t:
                edges.add((s, t, rel))
                nodes["taxon"].update((s, t))
    rows = set()
    with open(a.taxonomy, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            c, p = r["child"].strip(), r["parent"].strip()
            if c and p and c.lower() != p.lower():
                rows.add((c, p))
    write_out(a.out, edges, nodes, {"taxon": (sorted(rows), {}, None)})
    srcs_only = len({s for s, _t, _r in edges} - {c for c, _p in rows})
    print(f"  note: {srcs_only:,} species appear only as a source and have no taxonomy row; they can start a chain "
          f"but cannot be its bridge or answer")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="graph", required=True)
    p = sub.add_parser("primekg")
    p.add_argument("--kg", required=True)
    p.add_argument("--mondo", required=True)
    p.add_argument("--hpo", required=True)
    p.add_argument("--chebi", default="", help="ChEBI OBO file; adds the drug class tree")
    p = sub.add_parser("hetionet")
    p.add_argument("--edges", required=True)
    p.add_argument("--nodes", required=True)
    p.add_argument("--doid", required=True)
    p.add_argument("--uberon", required=True)
    p.add_argument("--mesh-trees", required=True)
    p = sub.add_parser("globi")
    p.add_argument("--edges", required=True)
    p.add_argument("--taxonomy", required=True)
    for q in sub.choices.values():
        q.add_argument("--out", required=True)
        q.add_argument("--max-descendants", type=int, default=400,
                       help="drop parents with more descendants than this (VAGUE-Page's cut)")
    a = ap.parse_args()
    for k, v in vars(a).items():
        if k not in ("out", "graph", "max_descendants") and isinstance(v, str) and v and not os.path.exists(v):
            sys.exit(f"missing input: {v}")
    print(f"prepare {a.graph} -> {a.out}")
    {"primekg": primekg, "hetionet": hetionet, "globi": globi}[a.graph](a)


if __name__ == "__main__":
    main()
