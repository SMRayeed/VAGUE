"""Directed child -> parent tables from an ontology, with the names a graph uses.

The same job VAGUE-Page's mondo_parents.py does for MONDO, made general: any OBO file (MONDO, HPO, Disease Ontology,
Uberon) or a MeSH tree-number table. Every ontology term becomes a possible child, named by the graph when the
graph has that id and by the ontology otherwise, so climbing two levels works even when the parent is not a graph
node. Parents with more than `max_desc` descendants are dropped, as in VAGUE-Page: a term like "disease" names nothing.

Standard library only.
"""
import csv
import gzip
import re
from collections import defaultdict, deque

SYN_RE = re.compile(r'^synonym:\s*"(.*?)"\s+(EXACT|RELATED|NARROW|BROAD)')


def _open(path):
    return gzip.open(path, "rt", encoding="utf-8", errors="replace") if path.endswith(".gz") \
        else open(path, encoding="utf-8", errors="replace")


def parse_obo(path, prefix, part_of=False, rels=()):
    """{id: {"name", "parents", "syn"}} for the non-obsolete terms whose id starts with `prefix:`.

    Parents are the is_a targets; with part_of=True the part_of targets too (anatomy, where the broader
    structure is the natural "family")."""
    terms, cur, version = {}, None, ""
    pre = prefix + ":"

    def flush():
        if cur and cur.get("id", "").startswith(pre) and not cur.get("obsolete") and cur.get("name"):
            terms[cur["id"]] = {"name": cur["name"], "parents": sorted(set(cur["parents"])), "syn": cur["syn"]}

    with _open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("["):
                flush()
                cur = {"parents": [], "syn": []} if line == "[Term]" else None
                continue
            if cur is None:
                if line.startswith("data-version:"):
                    version = line.split(":", 1)[1].strip()
                continue
            if line.startswith("id: "):
                cur["id"] = line[4:].strip()
            elif line.startswith("name: "):
                cur["name"] = line[6:].strip()
            elif line.startswith("is_a: "):
                p = line[6:].split("!")[0].strip().split(" ")[0]
                if p.startswith(pre):
                    cur["parents"].append(p)
            elif line.startswith("relationship: ") and (
                    (part_of and line.startswith("relationship: part_of ")) or line.split()[1] in rels):
                p = line.split()[2]
                if p.startswith(pre):
                    cur["parents"].append(p)
            elif line.startswith("synonym: "):
                m = SYN_RE.match(line)
                if m and m.group(2) == "EXACT":
                    cur["syn"].append(m.group(1).strip())
            elif line.startswith("is_obsolete: true"):
                cur["obsolete"] = True
    flush()
    return terms, version


def parse_mesh_trees(path, names_path=None):
    """The same structure from a MeSH tree-number table (mesh_id, mesh_name, mesh_tree_number), where a term's
    parents are the terms one tree level up. "Abdomen, Acute" also gets the synonym "Acute Abdomen"."""
    by_id, tree_to_id, names = defaultdict(list), {}, {}
    with _open(path) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            i, t = r["mesh_id"].strip(), r["mesh_tree_number"].strip()
            names[i] = r["mesh_name"].strip()
            by_id[i].append(t)
            tree_to_id[t] = i
    if names_path:
        with _open(names_path) as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                names.setdefault(r["mesh_id"].strip(), r["mesh_name"].strip())
    terms = {}
    for i, trees in by_id.items():
        parents = {tree_to_id[t.rsplit(".", 1)[0]] for t in trees if "." in t and t.rsplit(".", 1)[0] in tree_to_id}
        terms[i] = {"name": names[i], "parents": sorted(parents - {i}), "syn": flip_inverted(names[i])}
    return terms


def flip_inverted(name):
    """MeSH headings are inverted ("Abdomen, Acute"); text says "acute abdomen"."""
    parts = [p.strip() for p in name.split(",")]
    return [" ".join(parts[::-1])] if len(parts) == 2 and all(parts) else []


def descendant_counts(terms):
    kids = defaultdict(list)
    for c, v in terms.items():
        for p in v["parents"]:
            kids[p].append(c)
    counts = {}
    for node in kids:
        seen, q = set(), deque(kids[node])
        while q:
            n = q.popleft()
            if n not in seen:
                seen.add(n)
                q.extend(kids.get(n, ()))
        counts[node] = len(seen)
    return counts


def build(terms, id2name, max_desc=400):
    """(rows, synonyms, stats). rows: (child_name, parent_name); synonyms: {name: [exact synonyms]}.

    `id2name` maps ontology ids to the graph's own names, so the strings match the edge files exactly."""
    counts = descendant_counts(terms)

    def nm(i):
        return id2name.get(i) or terms[i]["name"]

    rows, broad = set(), 0
    for c, v in terms.items():
        for p in v["parents"]:
            if p not in terms:
                continue
            if counts.get(p, 0) > max_desc:
                broad += 1
                continue
            a, b = nm(c).strip(), nm(p).strip()
            if a and b and a.lower() != b.lower():
                rows.add((a, b))
    syn = {}
    for i, v in terms.items():
        own = nm(i)
        extra = [s for s in dict.fromkeys(v["syn"] + ([v["name"]] if v["name"] != own else []))
                 if len(s) >= 4 and s.lower() != own.lower()]
        if extra:
            syn[own] = extra
    in_graph = [i for i in id2name if i in terms]
    with_parent = {c for c, _ in rows}
    stats = {"terms": len(terms), "graph_ids": len(id2name), "graph_ids_in_ontology": len(in_graph),
             "graph_nodes_with_parent": sum(1 for i in in_graph if nm(i) in with_parent),
             "pairs": len(rows), "pairs_dropped_broad": broad,
             "broadest_kept": max((counts.get(p, 0) for p in terms if counts.get(p, 0) <= max_desc), default=0)}
    return sorted(rows), syn, stats


def pad_id(raw, prefix, pad=7):
    """PrimeKG stores '2816' for MONDO:0002816 and '1250' for HP:0001250. Grouped ids ('1200_1134') give None."""
    raw = str(raw).strip()
    if raw.upper().startswith(prefix.upper() + ":"):
        raw = raw.split(":", 1)[1]
    return f"{prefix}:{int(raw):0{pad}d}" if raw.isdigit() else None
