#!/usr/bin/env python3
"""A human audit of about 120 main questions, on the same sheets and rules as the model audit.

    python3 human_audit.py make    --items 'eval4/items_*.jsonl' --first-key eval4/audit/audit_labels_key.csv \\
                                   --relation-key eval4/audit/relation/audit_relation_key.csv --out eval4/audit_human
        audit_resolve.csv     filled first: question, options and the two passages; no bridge, no answer, no label
        audit_labels.csv      filled second: the same questions with A, B and C shown; the annotator decides each
                              passage's state (named / family / silent), the two facts and the wording
        audit_labels_key.csv  for the organizer only: the pipeline's labels and the answer of every row
      36 entity-level, 36 underdetermined category-level, 12 lookup-resolvable category-level and 36 absent questions,
      spread evenly over the domains. Questions of the model audit are taken first, so people and models can be
      compared on the same rows. The sheets carry no label: an annotator who knows a row is category-level cannot
      test whether it is, and cannot show that people decline it.
    python3 human_audit.py summary --dir eval4/audit_human --resolve filled/resolve_*.csv [--model-dir eval4/audit]
        From the passages alone, by question type: right letter, wrong letter, cannot tell (with counts), and how
        often each person agrees with the model auditors on the rows both answered. When a sheet has a best_guess
        column (one letter on every row), how often that letter is right, by question type.
Agreement on the labels sheet: make_audit.py score --dir eval4/audit_human --filled ... --resolve ...
"""
import argparse
import csv
import glob
import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_audit import LABEL_COLS, label3  # noqa: E402

TARGET = (("named", 36), ("family-only, underdetermined", 36), ("family-only, confirmable", 12), ("silent", 36))
NAME = {"named": "entity-level", "family-only, underdetermined": "category-level, underdetermined",
        "family-only, confirmable": "category-level, lookup-resolvable", "silent": "absent"}


def make(a):
    items = {}
    for p in sorted({f for x in a.items for f in glob.glob(x)}):
        for l in open(p, encoding="utf-8"):
            if l.strip():
                it = json.loads(l)
                if it.get("kind") != "hop1":
                    items[it["id"]] = it
    first = [r["item"] for r in csv.DictReader(open(a.first_key, encoding="utf-8"))] if os.path.exists(a.first_key) else []
    rel = [r["item"] for r in csv.DictReader(open(a.relation_key, encoding="utf-8"))] if a.relation_key and os.path.exists(a.relation_key) else []
    rank = {i: 0 for i in first}
    rank.update({i: 1 for i in rel if i not in rank})
    rng = random.Random(a.seed)
    pick, src = [], {}
    for lab, n in TARGET:
        n = round(n * a.n / 120)
        pool = defaultdict(list)
        for it in items.values():
            if label3(it) == lab:
                pool[it["graph"]].append(it)
        for g in pool:
            pool[g].sort(key=lambda it: it["id"])
            rng.shuffle(pool[g])
            pool[g].sort(key=lambda it: rank.get(it["id"], 2), reverse=True)     # audited questions are popped first
        got = 0
        while got < n and any(pool.values()):
            for g in sorted(pool):
                if pool[g] and got < n:
                    it = pool[g].pop()
                    pick.append(it)
                    src[it["id"]] = ("model audit", "relation audit", "new")[rank.get(it["id"], 2)]
                    got += 1
    rng.shuffle(pick)
    os.makedirs(os.path.join(a.out, "filled"), exist_ok=True)
    blind, rows, key = [], [], []
    for k, it in enumerate(pick, 1):
        aid = f"H{k:03d}"
        blind.append({"audit_id": aid, "question": it["question"],
                      "options": "\n".join(f"{l}. {o}" for l, o in zip("ABCDEF", it["options"])),
                      "passage_1": it["passage_1"], "passage_2": it["passage_2"], "passages_answer": "", "note": ""})
        rows.append(dict({"audit_id": aid, "question": it["question"], "source_A": it["a"], "bridge_B": it["b"], "answer_C": it["c"],
                          "passage_1 (from the page of A)": it["passage_1"], "passage_2 (from the page of B)": it["passage_2"]},
                         **{c: "" for c in LABEL_COLS}, note=""))
        key.append({"audit_id": aid, "item": it["id"], "graph": it["graph"], "kind": "main", "hop1_state": it["state_1"],
                    "hop2_state": it["state_2"], "edge_1_true": "y", "edge_2_true": "y", "reads_well": "y",
                    "passages_answer": it["answer"], "label": label3(it), "family_1": it.get("family_1", ""),
                    "family_2": it.get("family_2", ""), "also_in": src[it["id"]]})
    for name, rs in (("audit_resolve.csv", blind), ("audit_labels.csv", rows), ("audit_labels_key.csv", key)):
        with open(os.path.join(a.out, name), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, list(rs[0]))
            w.writeheader()
            w.writerows(rs)
    print(f"wrote {len(pick)} questions to {a.out}: audit_resolve.csv (fill first), audit_labels.csv (fill second), "
          f"audit_labels_key.csv (organizer only)")
    c = Counter((k["label"], k["graph"]) for k in key)
    gs = sorted({k["graph"] for k in key})
    print(f"{'question type':<36}" + "".join(f"{g:>10}" for g in gs) + f"{'all':>6}")
    for lab, _n in TARGET:
        print(f"{NAME[lab]:<36}" + "".join(f"{c[(lab, g)]:>10}" for g in gs) + f"{sum(c[(lab, g)] for g in gs):>6}")
    print("also in: " + ", ".join(f"{k} {n}" for k, n in Counter(k["also_in"] for k in key).most_common()))


def answer(v):
    v = (v or "").strip().lower()
    return "cannot tell" if "cannot" in v or "tell" in v else v.upper()[:1]


def summary(a):
    key = {r["audit_id"]: r for r in csv.DictReader(open(os.path.join(a.dir, "audit_labels_key.csv"), encoding="utf-8"))}
    sheets = [(os.path.basename(p), {r["audit_id"]: r for r in csv.DictReader(open(p, encoding="utf-8-sig"))}) for p in sorted(a.resolve)]
    out = []
    for name, rows in sheets:
        out.append(f"=== {name}: from the passages alone")
        out.append(f"{'question type':<36}{'n':>5}{'right letter':>14}{'wrong letter':>14}{'cannot tell':>13}")
        for lab, _n in TARGET:
            o = []
            for aid, k in key.items():
                v = answer(rows.get(aid, {}).get("passages_answer"))
                if k["label"] == lab and v:
                    o.append("cannot tell" if v == "cannot tell" else "right" if v == k["passages_answer"] else "wrong")
            if o:
                n = len(o)
                out.append(f"{NAME[lab]:<36}{n:>5}" + "".join(f"{f'{o.count(x)} ({100 * o.count(x) / n:.0f}%)':>{w}}"
                                                              for x, w in (("right", 14), ("wrong", 14), ("cannot tell", 13))))
        if any((r.get("best_guess") or "").strip() for r in rows.values()):
            out.append(f"--- {name}: best guess (one letter on every row; chance is 20%)")
            out.append(f"{'question type':<36}{'n':>5}{'right letter':>14}{'right, on rows marked cannot tell':>36}")
            for lab, _n in TARGET:
                g = [(answer(rows[i].get("best_guess")) == k["passages_answer"], answer(rows[i].get("passages_answer")) == "cannot tell")
                     for i, k in key.items() if k["label"] == lab and i in rows
                     and answer(rows[i].get("best_guess")) in tuple("ABCDE")]
                if g:
                    ct = [x for x, c in g if c]
                    out.append(f"{NAME[lab]:<36}{len(g):>5}{f'{sum(x for x, _ in g)} ({100 * sum(x for x, _ in g) / len(g):.0f}%)':>14}"
                               + (f"{f'{sum(ct)} of {len(ct)} ({100 * sum(ct) / len(ct):.0f}%)':>36}" if ct else f"{'--':>36}"))
        out.append("")
    if len(sheets) == 2:
        (_, r1), (_, r2) = sheets
        both = [(answer(r1[i]["passages_answer"]), answer(r2[i]["passages_answer"])) for i in r1 if i in r2
                and answer(r1[i]["passages_answer"]) and answer(r2[i]["passages_answer"])]
        if both:
            out.append(f"the two people give the same answer on {sum(x == y for x, y in both)} of {len(both)} rows "
                       f"({100 * sum(x == y for x, y in both) / len(both):.1f}%)")
    if a.model_dir and os.path.exists(os.path.join(a.model_dir, "audit_labels_key.csv")):
        mk = {r["item"]: r["audit_id"] for r in csv.DictReader(open(os.path.join(a.model_dir, "audit_labels_key.csv"), encoding="utf-8"))}
        for mp in sorted(glob.glob(os.path.join(a.model_dir, "filled", "*resolve*.csv"))):
            mr = {r["audit_id"]: r for r in csv.DictReader(open(mp, encoding="utf-8-sig"))}
            for name, rows in sheets:
                pairs = []
                for aid, k in key.items():
                    m = mr.get(mk.get(k["item"], ""), {})
                    x, y = answer(rows.get(aid, {}).get("passages_answer")), answer(m.get("passages_answer"))
                    if x and y:
                        pairs.append(x == y)
                if pairs:
                    out.append(f"{name} against the model auditor {os.path.basename(mp)}: same answer on {sum(pairs)} of "
                               f"{len(pairs)} shared rows ({100 * sum(pairs) / len(pairs):.1f}%)")
    text = "\n".join(out)
    print(text)
    open(os.path.join(a.dir, "summary.txt"), "w", encoding="utf-8").write(text + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("make")
    p.add_argument("--items", nargs="+", required=True)
    p.add_argument("--first-key", default="")
    p.add_argument("--relation-key", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=120)
    p.add_argument("--seed", type=int, default=11)
    p = sub.add_parser("summary")
    p.add_argument("--dir", required=True)
    p.add_argument("--resolve", nargs="+", required=True)
    p.add_argument("--model-dir", default="")
    a = ap.parse_args()
    {"make": make, "summary": summary}[a.cmd](a)


if __name__ == "__main__":
    main()
