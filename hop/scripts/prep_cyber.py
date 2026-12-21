#!/usr/bin/env python3
"""Cybersecurity domain from MITRE ATT&CK (Enterprise, STIX 2.1 bundle), in the layout chain_census.py reads.

    python3 prep_cyber.py --stix enterprise-attack.json --out work/cyber

Chain: threat group -uses-> software -uses-> technique. The technique hierarchy is the family:
sub-technique -> technique -> tactic ("LSASS Memory" -> "OS Credential Dumping" -> "Credential Access").
Text is the Wikipedia page of the group and of the software (ATT&CK's own descriptions are written by the graph's
makers, so they are not used). ATT&CK gives software no hierarchy, so the software's family comes from Wikidata:
the classes its Wikipedia article's item is an instance of ("WannaCry" -> ransomware, "Emotet" -> banking trojan),
and their parents (ransomware -> malware). Without network access (--no-wikidata) software has no family and no
chain is buildable. Group and software names are ATT&CK names; their aliases are synonyms, so a page
that calls APT28 "Fancy Bear" still names it. Revoked and deprecated objects are left out.
Standard library only.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict

GENERIC = {"software", "computer program", "free software", "application", "computer software", "malware",
           "computer virus", "proprietary software", "open-source software", "computer worm", "trojan horse",
           "software framework", "utility software", "command-line tool"}
# The broad classes above are kept only as second-level parents, where the breadth cap still applies to them.


def api(url, params, cache):
    q = url + "?" + urllib.parse.urlencode(params)
    p = os.path.join(cache, hashlib.sha1(q.encode()).hexdigest() + ".json")
    if os.path.exists(p):
        return json.load(open(p, encoding="utf-8"))
    for k in range(10):
        try:
            req = urllib.request.Request(q, headers={"User-Agent": "ara-research-pilot (academic research; batch job)"})
            with urllib.request.urlopen(req, timeout=60) as r:
                d = json.loads(r.read().decode("utf-8"))
            json.dump(d, open(p, "w", encoding="utf-8"))
            time.sleep(1.0)
            return d
        except urllib.error.HTTPError as e:
            wait = int(e.headers.get("Retry-After") or 0) if e.code in (429, 503) else 0
            if k == 9:
                print(f"  giving up on one request after 10 tries ({e.code}); continuing without it", flush=True)
                return {}
            time.sleep(max(wait, min(300, 5 * 2 ** k)))
        except Exception:                            # noqa: BLE001
            if k == 9:
                print("  giving up on one request after 10 tries; continuing without it", flush=True)
                return {}
            time.sleep(min(300, 5 * 2 ** k))


def software_families(names, cache):
    """{software name: {class labels}} with each class's own parents, from Wikidata (P31, then P279)."""
    os.makedirs(cache, exist_ok=True)
    qid = {}
    names = sorted(names)
    for i in range(0, len(names), 50):
        d = api("https://en.wikipedia.org/w/api.php", {"action": "query", "titles": "|".join(names[i:i + 50]),
                "prop": "pageprops", "ppprop": "wikibase_item", "redirects": 1, "format": "json", "formatversion": 2}, cache)
        q = d.get("query", {})
        back = {}
        for m in (q.get("normalized") or []) + (q.get("redirects") or []):
            back[m["to"]] = back.get(m["from"], m["from"])
        for pg in q.get("pages", []):
            item = (pg.get("pageprops") or {}).get("wikibase_item")
            if item:
                qid[back.get(pg["title"], pg["title"])] = item

    def claims(ids, prop):
        out = defaultdict(set)
        ids = sorted(set(ids))
        for i in range(0, len(ids), 50):
            d = api("https://www.wikidata.org/w/api.php", {"action": "wbgetentities", "ids": "|".join(ids[i:i + 50]),
                    "props": "claims|labels", "languages": "en", "format": "json"}, cache)
            for e, v in d.get("entities", {}).items():
                for c in (v.get("claims") or {}).get(prop, []):
                    val = ((c.get("mainsnak") or {}).get("datavalue") or {}).get("value") or {}
                    if val.get("id"):
                        out[e].add(val["id"])
        return out

    def labels(ids):
        lab = {}
        ids = sorted(set(ids))
        for i in range(0, len(ids), 50):
            d = api("https://www.wikidata.org/w/api.php", {"action": "wbgetentities", "ids": "|".join(ids[i:i + 50]),
                    "props": "labels", "languages": "en", "format": "json"}, cache)
            for e, v in d.get("entities", {}).items():
                l = ((v.get("labels") or {}).get("en") or {}).get("value")
                if l:
                    lab[e] = l
        return lab

    inst = claims(qid.values(), "P31")
    classes = {c for v in inst.values() for c in v}
    sup = claims(classes, "P279")
    lab = labels(classes | {c for v in sup.values() for c in v})
    first, second = defaultdict(set), set()
    for n, q in qid.items():
        for c in inst.get(q, ()):
            if c in lab and lab[c].lower() not in GENERIC:
                first[n].add(lab[c])
                for g in sup.get(c, ()):
                    if g in lab:
                        second.add((lab[c], lab[g]))
    return first, second, len(qid)


def variants(name):
    """Spellings a page may use for a technique name."""
    out = {name}
    if name.startswith("OS "):
        out.add(name[3:])
    out.add(re.sub(r"(?i)spearphishing", "spear-phishing", name))
    out.add(re.sub(r"(?i)spearphishing", "spear phishing", name))
    return [v for v in out if v != name and len(v) >= 4]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stix", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-descendants", type=int, default=400)
    ap.add_argument("--cache", default="cache/cyber_api", help="cache of Wikipedia and Wikidata answers")
    ap.add_argument("--no-wikidata", action="store_true")
    a = ap.parse_args()
    objs = json.load(open(a.stix, encoding="utf-8"))["objects"]
    live = [o for o in objs if not o.get("revoked") and not o.get("x_mitre_deprecated")]
    by_id = {o["id"]: o for o in live}
    tactic = {o.get("x_mitre_shortname"): o["name"] for o in live if o["type"] == "x-mitre-tactic"}
    kind = {"intrusion-set": "group", "malware": "software", "tool": "software", "attack-pattern": "technique"}
    name = {i: o["name"].strip() for i, o in by_id.items() if o["type"] in kind}
    edges, nodes = set(), defaultdict(set)
    sub_of = {}
    for o in live:
        if o["type"] != "relationship" or o["source_ref"] not in name or o["target_ref"] not in name:
            continue
        s, t, rt = o["source_ref"], o["target_ref"], o["relationship_type"]
        ks, kt = kind[by_id[s]["type"]], kind[by_id[t]["type"]]
        if rt == "uses" and ks == "group" and kt == "software":
            edges.add((name[s], name[t], "uses software"))
        elif rt == "uses" and ks == "software" and kt == "technique":
            edges.add((name[s], name[t], "uses technique"))
        elif rt == "subtechnique-of":
            sub_of[s] = t
        else:
            continue
    for s, t, rel in edges:
        nodes["group" if rel == "uses software" else "software"].add(s)
        nodes["software" if rel == "uses software" else "technique"].add(t)
    # technique families: a sub-technique's parent technique, and every technique's tactics
    par = defaultdict(set)
    for i, o in by_id.items():
        if o["type"] != "attack-pattern" or i not in name:
            continue
        if i in sub_of and sub_of[i] in name:
            par[name[i]].add(name[sub_of[i]])
        else:
            for k in o.get("kill_chain_phases", []):
                if k.get("kill_chain_name") == "mitre-attack" and k.get("phase_name") in tactic:
                    par[name[i]].add(tactic[k["phase_name"]])
    # sub-techniques also climb to their parent's tactics at depth 2, through the parent's own rows
    desc = defaultdict(set)
    for c, ps in par.items():
        for p in ps:
            desc[p].add(c)
            for g in par.get(p, ()):
                desc[g].add(c)
    rows = sorted((c, p) for c, ps in par.items() for p in ps if len(desc[p]) <= a.max_descendants)
    dropped = sorted({p for ps in par.values() for p in ps if len(desc[p]) > a.max_descendants})
    srows, n_linked = set(), 0
    if not a.no_wikidata:
        first, second, n_linked = software_families(nodes["software"], a.cache)
        srows = {(n, c) for n, cs in first.items() for c in cs} | second
        kids = defaultdict(set)
        for c, p in srows:
            kids[p].add(c)
        def ndesc(p, seen=None):                     # noqa: E306
            seen = seen if seen is not None else set()
            for k in kids.get(p, ()):
                if k not in seen:
                    seen.add(k)
                    ndesc(k, seen)
            return len(seen)
        srows = {(c, p) for c, p in srows if ndesc(p) <= a.max_descendants}
    syn = {"technique": {}, "group": {}, "software": {}}
    for i, o in by_id.items():
        if i not in name:
            continue
        k = kind[o["type"]]
        al = [x for x in (o.get("aliases") or []) + (o.get("x_mitre_aliases") or []) if x != name[i] and len(x) >= 3]
        al += variants(name[i]) if k == "technique" else []
        if al:
            syn[k][name[i]] = sorted(set(al))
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
    with open(os.path.join(a.out, "parents_technique.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["child", "parent"])
        w.writerows(rows)
    with open(os.path.join(a.out, "parents_software.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["child", "parent"])
        w.writerows(sorted(srows))
    for k, v in syn.items():
        json.dump(v, open(os.path.join(a.out, f"synonyms_{k}.json"), "w", encoding="utf-8"))
    json.dump({"relations": {"uses software": ["group", "software"], "uses technique": ["software", "technique"]},
               "pairs": [["uses software", "uses technique"]], "depth": 2,
               "about": {"uses software -> uses technique": "cybersecurity: group -> software -> technique"}},
              open(os.path.join(a.out, "spec.json"), "w", encoding="utf-8"), indent=1)
    print(f"cyber: {len(nodes['group'])} groups, {len(nodes['software'])} software, {len(nodes['technique'])} techniques; "
          f"{sum(r == 'uses software' for *_x, r in edges):,} group-software and {sum(r == 'uses technique' for *_x, r in edges):,} "
          f"software-technique edges; {len(rows):,} technique family rows; {n_linked} software linked to Wikidata, "
          f"{len({c for c, _p in srows if c in nodes['software']})} with a family"
          + (f"; dropped as too broad: {', '.join(dropped)}" if dropped else ""))


if __name__ == "__main__":
    main()
