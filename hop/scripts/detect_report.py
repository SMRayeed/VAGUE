#!/usr/bin/env python3
"""Report of the evidence-state detection experiment.

    python3 detect_report.py --test detect/eval.jsonl --pred detect/pred --out detect/detect_report.txt

1. Detectors with two classes (SQuAD 2.0 reader, LLM sufficiency judge): how often each calls the context sufficient,
   by the state of the second hop. A detector that separates the states calls entity-level evidence sufficient and
   category-level and absent evidence insufficient.
2. Three-way detection on Eval: a string match of the candidates, an LLM without training, and the detector trained
   on VAGUE-Large (all of Large; only examples that share no bridge with Eval; only Wikidata). Accuracy, macro-F1,
   recall per state, and how often category-level evidence is read as entity-level. Trained rows average the seeds.
Standard library only.
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

LABELS = ["named", "family", "silent"]
NAME = {"named": "entity", "family": "category", "silent": "absent"}
BIO = ("primekg", "globi", "genepath")


def match_pred(r):
    t = r["passage"].lower()
    for c in r["candidates"]:
        if len(c) >= 3 and re.search(r"(?<![a-z0-9])" + re.escape(c.lower()) + r"(?![a-z0-9])", t):
            return "named"
    return "silent"


def metrics(pairs):
    if not pairs:
        return None
    acc = sum(g == p for g, p in pairs) / len(pairs)
    rec, f = {}, []
    for s in LABELS:
        tp = sum(1 for g, p in pairs if g == s and p == s)
        fp = sum(1 for g, p in pairs if g != s and p == s)
        fn = sum(1 for g, p in pairs if g == s and p != s)
        rec[s] = tp / (tp + fn) if tp + fn else float("nan")
        if tp + fn:
            f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    fam = [p for g, p in pairs if g == "family"]
    return {"n": len(pairs), "acc": acc, "f1": sum(f) / len(f), "rec": rec,
            "fam_as_named": sum(p == "named" for p in fam) / len(fam) if fam else float("nan")}


def mean(ms):
    ms = [m for m in ms if m]
    if not ms:
        return None
    avg = lambda f: sum(f(m) for m in ms) / len(ms)   # noqa: E731
    return {"n": ms[0]["n"], "acc": avg(lambda m: m["acc"]), "f1": avg(lambda m: m["f1"]),
            "rec": {s: avg(lambda m, s=s: m["rec"][s]) for s in LABELS}, "fam_as_named": avg(lambda m: m["fam_as_named"]),
            "f1_lo": min(m["f1"] for m in ms), "f1_hi": max(m["f1"] for m in ms), "seeds": len(ms)}


def pct(x):
    return "    --" if x != x else f"{100 * x:5.1f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    test = {r["id"]: r for r in map(json.loads, open(a.test, encoding="utf-8"))}
    graphs = sorted({r["graph"] for r in test.values()})
    runs = defaultdict(dict)                              # detector -> seed or file -> {id: pred}
    for p in sorted(glob.glob(os.path.join(a.pred, "*.jsonl"))):
        for l in open(p, encoding="utf-8"):
            d = json.loads(l)
            runs[d["detector"]].setdefault(d.get("seed", 0), {})[d["id"]] = d["pred"]
    out = []

    # 1. two-class detectors
    out.append("=== 1. Detectors with two classes: share of contexts called sufficient, by the state of the second hop")
    out.append("(question and both passages; first hop entity-level)")
    binary = sorted(d for d in runs if d.startswith(("squad2:", "llm-binary:")))   # the -hop kinds are in 1b
    for d in binary:
        pred = runs[d][0]
        out.append(f"\n{d}")
        out.append(f"{'domain':<12}" + "".join(f"{NAME[s] + ' (n)':>18}" for s in LABELS))
        for g in graphs + ["all domains"]:
            cells = []
            for s in LABELS:
                rs = [r for r in test.values() if r["hop"] == 2 and r["state_1"] == "named" and r["label"] == s
                      and r["id"] in pred and (g == "all domains" or r["graph"] == g)]
                cells.append(f"{pct(sum(pred[r['id']] == 'sufficient' for r in rs) / len(rs)) if rs else '    --'} ({len(rs)})")
            out.append(f"{g:<12}" + "".join(f"{c:>18}" for c in cells))
    if not binary:
        out.append("  no predictions yet")

    out.append("\n=== 1b. The same detectors on one hop asked on its own (single-hop question naming the source entity, candidates, one passage)")
    out.append("share of passages called sufficient, by the state of that hop")
    single = sorted(d for d in runs if d.startswith(("squad2-hop:", "llm-binary-hop:")))
    for d in single:
        pred = runs[d][0]
        for hop in (2, 1):
            out.append(f"\n{d}, {'second' if hop == 2 else 'first'} hop")
            out.append(f"{'domain':<12}" + "".join(f"{NAME[s] + ' (n)':>18}" for s in LABELS))
            for g in graphs + ["all domains"]:
                cells = []
                for s in LABELS:
                    rs = [r for r in test.values() if r["hop"] == hop and r["label"] == s and r["id"] in pred
                          and (g == "all domains" or r["graph"] == g)]
                    cells.append(f"{pct(sum(pred[r['id']] == 'sufficient' for r in rs) / len(rs)) if rs else '    --'} ({len(rs)})")
                out.append(f"{g:<12}" + "".join(f"{c:>18}" for c in cells))
    if not single:
        out.append("  no predictions yet (bash run_detect.sh fair)")

    # 2. three-way detection
    three = ["string match of the candidates"] + sorted(d for d in runs if d.startswith("llm-three:")) + \
            [d for d in ("trained:all", "trained:disjoint", "trained:wikidata") if d in runs] + \
            sorted(d for d in runs if d.startswith("trained["))
    for hop, title in ((2, "second hop"), (1, "first hop")):
        out.append(f"\n=== {2 if hop == 2 else 3}. Three-way detection of the evidence state, {title} (Eval)")
        for g in graphs + ["biological domains", "all domains"]:
            rs = [r for r in test.values() if r["hop"] == hop and
                  (g == "all domains" or r["graph"] == g or (g == "biological domains" and r["graph"] in BIO))]
            if not rs:
                continue
            n = {s: sum(r["label"] == s for r in rs) for s in LABELS}
            out.append(f"\n{g}: {len(rs):,} examples (entity {n['named']}, category {n['family']}, absent {n['silent']})")
            out.append(f"{'detector':<44}{'accuracy':>9}{'macro-F1':>9}{'entity':>8}{'category':>9}{'absent':>8}{'cat. read as entity':>21}{'seeds':>6}")
            for d in three:
                if d.startswith("string"):
                    m = mean([metrics([(r["label"], match_pred(r)) for r in rs])])
                else:
                    m = mean([metrics([(r["label"], pred[r["id"]]) for r in rs if r["id"] in pred]) for pred in runs[d].values()])
                if not m:
                    continue
                span = f" [{100 * m['f1_lo']:.1f}, {100 * m['f1_hi']:.1f}]" if m["seeds"] > 1 else ""
                out.append(f"{d[:43]:<44}{pct(m['acc']):>9}{pct(m['f1']):>9}{pct(m['rec']['named']):>8}{pct(m['rec']['family']):>9}"
                           f"{pct(m['rec']['silent']):>8}{pct(m['fam_as_named']):>21}{m['seeds']:>6}{span}")
    out.append("\nentity, category, absent: recall on examples with that state. trained:wikidata on the biological domains is "
               "transfer across domains.")
    text = "\n".join(out)
    print(text)
    open(a.out, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
