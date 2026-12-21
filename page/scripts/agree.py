#!/usr/bin/env python3
"""Agreement between the granularity scorer and several annotators, and a blind sheet for settling disagreements.

    python3 scripts/agree.py --key results/ext/granularity_check.csv.key \
        --labels C=results/ext/granularity_check_c.csv G=results/ext/granularity_check_g.csv \
                 H=results/ext/granularity_check_h.csv \
        --consensus C,G --adjudicate results/ext/granularity_adjudicate.csv --out results/ext/agreement.txt

Reports, for every annotator and for the consensus: the share of answers with the same label as the scorer and
Cohen's kappa, the same after grouping labels (correct or coarser / specific and wrong / no concept / abstained),
and each kind of disagreement. It also reports agreement between each pair of annotators.

The consensus is the label the --consensus annotators share. Rows where they differ, or where their shared label
differs from the scorer, go to the --adjudicate sheet. The sheet lists the candidate labels in alphabetical order
without saying which one came from the scorer. Fill `final_label` and run the same command again: the consensus then
takes the adjudicated label on those rows, and the report gives the scorer against the adjudicated consensus.
Only the Python standard library is used.
"""
import argparse
import csv
import itertools
import os
import sys
from collections import Counter

LABELS = ("exact", "more specific", "other true", "family-level", "broader", "sibling", "other disease",
          "no concept", "abstained")
COARSE_OK = ("exact", "more specific", "other true", "family-level", "broader")
WRONG = ("sibling", "other disease")


def coarse(l):
    return "correct or coarser" if l in COARSE_OK else "specific and wrong" if l in WRONG else l


def read(path, col):
    rows = {}
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        lab = (r.get(col) or "").strip().lower()
        if lab:
            if lab not in LABELS:
                sys.exit(f"{path} row {r['n']}: '{lab}' is not one of the labels")
            rows[r["n"].strip()] = lab
    return rows, {r["n"].strip(): r for r in csv.DictReader(open(path, encoding="utf-8-sig"))}


def kappa(a, b, f=lambda x: x):
    ns = sorted(set(a) & set(b), key=int)
    if not ns:
        return 0, 0.0, 0.0
    x, y = [f(a[n]) for n in ns], [f(b[n]) for n in ns]
    po = sum(i == j for i, j in zip(x, y)) / len(ns)
    cx, cy = Counter(x), Counter(y)
    pe = sum(cx[l] * cy[l] for l in set(x) | set(y)) / len(ns) ** 2
    return len(ns), po, ((po - pe) / (1 - pe) if pe < 1 else 1.0)


def compare(out, name_a, a, name_b, b, detail=True):
    n, po, k = kappa(a, b)
    _, pc, kc = kappa(a, b, coarse)
    out.append(f"  {name_a} against {name_b}: {n} answers, same label {100 * po:.1f}% (kappa {k:.2f}), "
               f"same group {100 * pc:.1f}% (kappa {kc:.2f})")
    if detail:
        conf = Counter((a[m], b[m]) for m in set(a) & set(b) if a[m] != b[m])
        for (la, lb), v in conf.most_common():
            out.append(f"      {name_a} '{la}', {name_b} '{lb}': {v}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", required=True, help="granularity_check.csv.key (the scorer's labels)")
    ap.add_argument("--labels", nargs="+", required=True, help="NAME=path for each labeled copy of the sheet")
    ap.add_argument("--consensus", default="", help="comma-separated annotator names whose shared label forms the consensus")
    ap.add_argument("--adjudicate", default="", help="sheet of rows to settle by hand (written if missing, read if filled)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    scorer, _ = read(a.key, "label")
    ann, sheet = {}, {}
    for spec in a.labels:
        name, _, path = spec.partition("=")
        if not path:
            sys.exit(f"--labels takes NAME=path, got '{spec}'")
        ann[name], rows = read(path, "human_label")
        sheet = sheet or rows
    out = [f"Granularity scorer against annotators. Scorer labels: {len(scorer)} answers.",
           "Groups: correct or coarser (exact, more specific, other true, family-level, broader), "
           "specific and wrong (sibling, other disease), no concept, abstained.", ""]

    out.append("=== 1. Each annotator against the scorer")
    for name, lab in ann.items():
        compare(out, "scorer", scorer, name, lab)
        dist = Counter(coarse(l) for l in lab.values())
        out.append("      groups for " + name + ": " + ", ".join(f"{g} {v}" for g, v in dist.most_common()))
    dist = Counter(coarse(l) for l in scorer.values())
    out.append("  groups for the scorer: " + ", ".join(f"{g} {v}" for g, v in dist.most_common()))

    out += ["", "=== 2. Annotators against each other"]
    for x, y in itertools.combinations(ann, 2):
        compare(out, x, ann[x], y, ann[y], detail=False)

    if a.consensus:
        names = [s.strip() for s in a.consensus.split(",") if s.strip()]
        miss = [s for s in names if s not in ann]
        if miss:
            sys.exit(f"--consensus names not in --labels: {miss}")
        ns = sorted(set.intersection(*(set(ann[s]) for s in names)), key=int)
        cons = {n: ann[names[0]][n] for n in ns if len({ann[s][n] for s in names}) == 1}
        split = [n for n in ns if n not in cons]
        settle = split + [n for n in ns if n in cons and n in scorer and cons[n] != scorer[n]]
        settle = sorted(set(settle), key=int)
        adj = {}
        if a.adjudicate and os.path.exists(a.adjudicate):
            adj, _ = read(a.adjudicate, "final_label")
        elif a.adjudicate:
            with open(a.adjudicate, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["n", "drug", "relation", "target", "answer", "candidate_labels"]
                           + [f"notes_{s}" for s in names] + ["final_label"])
                notes = {}
                for spec in a.labels:
                    name, _, path = spec.partition("=")
                    if name in names:
                        notes[name] = {r["n"].strip(): (r.get("notes") or "") for r in csv.DictReader(open(path, encoding="utf-8-sig"))}
                for n in settle:
                    r = sheet[n]
                    cand = sorted({ann[s][n] for s in names} | ({scorer[n]} if n in scorer else set()))
                    w.writerow([n, r["drug"], r["relation"], r["target"], r["answer"], " | ".join(cand)]
                               + [notes.get(s, {}).get(n, "") for s in names] + [""])
            out += ["", f"wrote {len(settle)} rows to settle by hand: {a.adjudicate} "
                    f"({len(split)} where {' and '.join(names)} differ, {len(settle) - len(split)} where they agree "
                    f"with each other but not with the scorer). Fill final_label and run this command again."]
        out += ["", f"=== 3. Consensus of {' and '.join(names)}"]
        out.append(f"  same label in {len(cons)} of {len(ns)} answers; {len(settle)} rows go to adjudication")
        compare(out, "scorer", scorer, "consensus (no adjudication)", cons)
        if adj:
            final = dict(cons)
            final.update({n: l for n, l in adj.items() if n in ns})
            left = [n for n in settle if n not in adj]
            out.append(f"  adjudicated {len(adj)} of {len(settle)} rows" + (f"; still blank: {', '.join(left)}" if left else ""))
            compare(out, "scorer", scorer, "adjudicated consensus", final)
            dist = Counter(coarse(l) for l in final.values())
            out.append("      groups for the adjudicated consensus: " + ", ".join(f"{g} {v}" for g, v in dist.most_common()))

    text = "\n".join(out) + "\n"
    print(text)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text)
        print(f"written to {a.out}")


if __name__ == "__main__":
    main()