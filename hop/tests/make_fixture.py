#!/usr/bin/env python3
"""A made-up graph, its pages and its name caches, so the census can run with no network.

    python3 tests/make_fixture.py --root /some/empty/dir

Writes <root>/work/fixture (the layout prep_graphs.py produces), <root>/cache/{wiki,names}, and
<root>/truth.csv with the state every page was written to have. Drugs treat diseases, diseases present signs;
each page names a partner in full, names only its family, or leaves it out. A few traps are planted on purpose:
a name that sits only inside an infobox, an alias that is another entity's name, and an entity whose title
redirects to its family's article. tests/check_fixture.py compares the census with truth.csv.

Also writes tiny PrimeKG-, OBO- and GloBI-style inputs in <root>/raw, so prep_graphs.py can be exercised.
"""
import argparse
import csv
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import name_tiers as nt  # noqa: E402

SYL = ["ba", "co", "du", "fe", "gi", "ha", "ju", "ke", "lo", "mi", "nu", "pa", "ri", "so", "tu", "ve", "wo", "za"]
FILL = ("This entry is described in several reference works and has been reviewed by more than one group. "
        "Its history, naming and classification have changed over the years and remain under discussion. ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    used = set()

    def word(n=3):
        while True:
            w = "".join(rng.choice(SYL) for _ in range(n))
            if w not in used:
                used.add(w)
                return w

    work = os.path.join(a.root, "work", "fixture")
    wiki, names = os.path.join(a.root, "cache", "wiki"), os.path.join(a.root, "cache", "names")
    os.makedirs(work, exist_ok=True)

    def family_tree(n_fam, n_leaf, suffix, leaf_suffix):
        par, leaves = [], []
        for _ in range(n_fam):
            top = word(4) + " " + suffix + " group"
            fam = word(4) + " " + suffix
            par.append((fam, top))
            for _ in range(n_leaf):
                leaf = word(3) + " " + word(2) + leaf_suffix
                par.append((leaf, fam))
                leaves.append((leaf, fam))
        return par, leaves

    dis_par, diseases = family_tree(8, 6, "disorder", "itis")
    sig_par, signs = family_tree(10, 6, "sign", "osis")
    fam_of = dict(diseases + signs)
    drugs = [word(4) + "ine" for _ in range(160)]
    treats = {d: rng.sample([x for x, _ in diseases], rng.choice([2, 3])) for d in drugs}
    presents = {d: rng.sample([x for x, _ in signs], rng.choice([4, 5, 6])) for d, _ in diseases}

    # name caches: aliases, and the traps
    alias = {}
    for e, _f in rng.sample(diseases, 10) + rng.sample(signs, 12):
        alias[e] = word(4) + " syndrome"
    trap_other = diseases[0][0]                 # carries another disease's name as an alias: must be ignored
    trap_family = signs[0][0]                   # its title redirects to its family's article
    fam_common = word(4) + " complaints"        # a common name of that family
    for e in [x for x, _ in diseases + signs] + sorted(set(fam_of.values())) + drugs:
        v = [alias[e]] if e in alias else []
        if e == trap_other:
            v.append(diseases[1][0])
        if e == trap_family or e == fam_of[trap_family]:
            v.append(fam_common)
        nt.write_names(names, "redir", e, {"synonyms": [], "vernacular": v, "ancestors": []})
        final = fam_of[trap_family] if e == trap_family else e
        nt.write_names(names, "final", e, {"final": final})

    truth = []

    def write_page(src, partners, hop, reverse_of=()):
        """A page for `src` that names, half-names or omits each partner."""
        mode = rng.random()
        if mode < 0.10:
            nt.write_article(wiki, src, "")                     # no article
            return
        if mode < 0.16:
            nt.write_article(wiki, src, f"'''{src}''' is a short entry.")   # stub
            return
        parts = [f"'''{src}''' is an entry in this made-up reference. "]
        box, rows, fams_shown = [], [], set()
        for t in partners:
            u = rng.random()
            if u < 0.30:
                shown = alias.get(t, t) if rng.random() < 0.5 else t
                if t == trap_family:
                    shown = t
                parts.append(f"It is linked in the records to [[{shown}]] in most reports. ")
                state = "named"
            elif u < 0.60:
                shown = fam_common if (fam_of[t] == fam_of[trap_family] and rng.random() < 0.5) else fam_of[t]
                parts.append(f"Reports describe a link to some kind of {shown}, without more detail. ")
                state = "family"
                fams_shown.add(fam_of[t])
            else:
                state = "silent"
                if rng.random() < 0.25:
                    box.append(t)                               # named only inside the infobox
            rows.append((t, state))
        # a partner left out is still "family only" when the page names its family for another partner
        truth.extend((hop, src, t, "family" if st == "silent" and fam_of[t] in fams_shown else st) for t, st in rows)
        for r in reverse_of:
            parts.append(f"It has also been studied together with {r}. ")
        if box:
            parts.insert(0, "{{Infobox entry | related = " + ", ".join(f"[[{b}]]" for b in box) + " }}\n")
        text = "".join(parts)
        while len(text) < 3400:
            text += FILL
        nt.write_article(wiki, src, text)

    treated_by = {}
    for d, ds in treats.items():
        for x in ds:
            treated_by.setdefault(x, []).append(d)
    for d in drugs:
        write_page(d, treats[d], 1)
    for d, _ in diseases:
        rev = rng.sample(treated_by.get(d, []), min(2, len(treated_by.get(d, []))))
        write_page(d, presents[d], 2, reverse_of=rev)
    for s, _ in signs:
        if rng.random() < 0.7:
            text = f"'''{s}''' is a sign. It is seen in " + ", ".join(
                d for d in presents if s in presents[d] and rng.random() < 0.5) + ". "
            nt.write_article(wiki, s, text + FILL * 30)

    with open(os.path.join(work, "edges.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "target", "relation"])
        w.writerows((d, x, "treats") for d in drugs for x in treats[d])
        w.writerows((d, s, "presents") for d in presents for s in presents[d])
    with open(os.path.join(work, "nodes.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "type"])
        w.writerows((d, "drug") for d in drugs)
        w.writerows((d, "disease") for d, _ in diseases)
        w.writerows((s, "sign") for s, _ in signs)
    for typ, rows in (("disease", dis_par), ("sign", sig_par)):
        with open(os.path.join(work, f"parents_{typ}.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["child", "parent"])
            w.writerows(rows)
    with open(os.path.join(a.root, "truth.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["hop", "source", "target", "state"])
        w.writerows(truth)

    # ---- tiny raw inputs for prep_graphs.py
    raw = os.path.join(a.root, "raw")
    os.makedirs(raw, exist_ok=True)
    cols = ["relation", "display_relation", "x_index", "x_id", "x_type", "x_name", "x_source",
            "y_index", "y_id", "y_type", "y_name", "y_source"]
    with open(os.path.join(raw, "kg.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for k in range(1, 7):
            w.writerow(["indication", "indication", k, f"DB{k:05d}", "drug", f"drug{k}", "DrugBank",
                        100 + k, str(10 + k), "disease", f"disease {k}", "MONDO"])
            w.writerow(["indication", "indication", 100 + k, str(10 + k), "disease", f"disease {k}", "MONDO",
                        k, f"DB{k:05d}", "drug", f"drug{k}", "DrugBank"])
            w.writerow(["contraindication", "contraindication", k, f"DB{k:05d}", "drug", f"drug{k}", "DrugBank",
                        200, "11_12", "disease", "grouped disease", "MONDO_grouped"])
            w.writerow(["disease_phenotype_positive", "phenotype present", 100 + k, str(10 + k), "disease",
                        f"disease {k}", "MONDO", 300 + k, str(20 + k), "effect/phenotype", f"Feature {k}", "HPO"])
    for name, prefix, lo, label in (("mondo.obo", "MONDO", 10, "disease"), ("hp.obo", "HP", 20, "Feature")):
        with open(os.path.join(raw, name), "w") as fh:
            fh.write(f"format-version: 1.2\ndata-version: test\n\n[Term]\nid: {prefix}:0000001\nname: root {label}\n\n"
                     f"[Term]\nid: {prefix}:0000002\nname: {label} family\nis_a: {prefix}:0000001 ! root\n\n")
            for k in range(1, 7):
                fh.write(f"[Term]\nid: {prefix}:{lo + k:07d}\nname: ontology name {k}\n"
                         f'synonym: "{label} alias {k}" EXACT []\nis_a: {prefix}:0000002 ! family\n\n')
    with open(os.path.join(raw, "globi_edges.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "target", "relation", "n_records"])
        w.writerows([["Aba cus", "Bebe dus", "parasiteOf", 2], ["Bebe dus", "Coco nus", "eats", 5],
                     ["Bebe dus", "Coco lus", "eats", 1]])
    with open(os.path.join(raw, "globi_child_parent.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["child", "parent"])
        w.writerows([["Bebe dus", "Bebe"], ["Coco nus", "Coco"], ["Coco lus", "Coco"], ["Coco", "Cocoidae"]])
    json.dump({"trap_other": trap_other, "trap_family": trap_family, "family_common_name": fam_common},
              open(os.path.join(a.root, "traps.json"), "w"))
    print(f"fixture: {len(drugs)} drugs, {len(diseases)} diseases, {len(signs)} signs, {len(truth)} labeled edges")


if __name__ == "__main__":
    main()
