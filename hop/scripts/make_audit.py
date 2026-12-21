#!/usr/bin/env python3
"""Sheets for the human audit, and the agreement numbers once they are filled in.

    python3 make_audit.py make  --items full/items_*.jsonl --answers full/answers --judged full/judged_answers --out full/audit
    python3 make_audit.py score --dir full/audit --filled annotator1.csv annotator2.csv

`make` writes, into --out:
    audit_labels.csv        --n-items questions, spread evenly over domains, item kinds and cells. Each row has the
                            question, the bridge, the answer, both passages, and empty columns for the annotator:
                              hop1_state, hop2_state   named / family / silent, judged from the passage alone
                              edge_1_true, edge_2_true  y / n: is the fact A -> B (B -> C) true?
                              reads_well                y / n: is the question natural and unambiguous?
    audit_resolve.csv       the main items of the same sample WITHOUT the bridge or the answer: question, options and the
                            two passages, and one empty column:
                              passages_answer           from the two passages alone, which option is the answer?
                                                        a letter, or "cannot tell"
                            Annotators fill this sheet FIRST, before audit_labels.csv shows them the answers.
    audit_labels_key.csv    the labels of the same rows (keep away from annotators)
    audit_judge.csv         --n-judge open-ended answers with the question and the reference names, and an empty
                            column `verdict` (correct / family / wrong / declined)
    audit_judge_key.csv     the judge's verdicts for those rows
Rows are in random order and carry only an audit id, so a sheet shows neither the label nor the domain's cell.

`score` compares each filled sheet with the key and, with two sheets, the annotators with each other:
agreement and Cohen's kappa per column. Standard library only.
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

LABEL_COLS = ["hop1_state", "hop2_state", "edge_1_true", "edge_2_true", "reads_well"]
FAMILY_WEIGHT = 2          # groups with a family-only hop are drawn twice as often: the resolvability question is theirs


def write(path, cols, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def spread(groups, n, rng, weight=lambda k: 1):
    """n rows, taken from each group in turn, `weight(group)` rows per turn."""
    for g in groups.values():
        rng.shuffle(g)
    out, keys = [], sorted(groups)
    while len(out) < n and any(groups[k] for k in keys):
        for k in keys:
            for _ in range(weight(k)):
                if groups[k] and len(out) < n:
                    out.append(groups[k].pop())
    rng.shuffle(out)
    return out


def make(a):
    from pilot_eval import open_question, score_open
    rng = random.Random(a.seed)
    items = {}
    for p in sorted(sum((glob.glob(x) for x in a.items), [])):
        for l in open(p, encoding="utf-8"):
            it = json.loads(l)
            items[it["id"]] = it
    if not items:
        sys.exit("no items found")
    os.makedirs(a.out, exist_ok=True)
    groups = defaultdict(list)
    for it in items.values():
        groups[(it["graph"], it.get("kind", "main"), it["state_1"], it["state_2"])].append(it)
    rows, key, blind = [], [], []
    fam_w = lambda k: FAMILY_WEIGHT if "family" in k[2:] else 1   # noqa: E731
    for k, it in enumerate(spread(groups, a.n_items, rng, fam_w), 1):
        aid = f"{a.id_prefix}{k:03d}"
        main = it.get("kind") != "hop1"
        rows.append({"audit_id": aid, "question": it["question"], "source_A": it["a"], "bridge_B": it["b"], "answer_C": it["c"],
                     "passage_1 (from the page of A)": it["passage_1"], "passage_2 (from the page of B)": it["passage_2"]})
        if main:
            blind.append({"audit_id": aid, "question": it["question"],
                          "options": "\n".join(f"{l}. {o}" for l, o in zip("ABCDEF", it["options"])),
                          "passage_1": it["passage_1"], "passage_2": it["passage_2"], "passages_answer": ""})
        key.append({"audit_id": aid, "item": it["id"], "graph": it["graph"], "kind": it.get("kind", "main"),
                    "hop1_state": it["state_1"], "hop2_state": it["state_2"], "edge_1_true": "y", "edge_2_true": "y",
                    "reads_well": "y", "passages_answer": it["answer"] if main else "",
                    "label": label3(it) if main else "first-hop item",
                    "family_1": it.get("family_1", ""), "family_2": it.get("family_2", "")})
    cols = ["audit_id", "question", "source_A", "bridge_B", "answer_C", "passage_1 (from the page of A)",
            "passage_2 (from the page of B)"] + LABEL_COLS + ["note"]
    blind.sort(key=lambda r: r["audit_id"])
    write(os.path.join(a.out, "audit_resolve.csv"),
          ["audit_id", "question", "options", "passage_1", "passage_2", "passages_answer", "note"], blind)
    print(f"wrote {len(blind)} main items to {a.out}/audit_resolve.csv (no bridge, no answer; fill it first)")
    write(os.path.join(a.out, "audit_labels.csv"), cols, rows)
    write(os.path.join(a.out, "audit_labels_key.csv"), list(key[0]), key)
    print(f"wrote {len(rows)} items to {a.out}/audit_labels.csv (from {len(groups)} groups of domain, kind and cell)")

    judged = []
    for p in sorted(glob.glob(os.path.join(a.judged, "*.jsonl"))) if a.judged else []:
        judged += [json.loads(l) for l in open(p, encoding="utf-8")]
    if not judged:
        print("no judge verdicts found; audit_judge.csv not written (run the judge first, then this step again)")
        return
    g2 = defaultdict(list)
    for j in judged:
        if j["id"] in items:
            g2[(items[j["id"]]["graph"], j["verdict"])].append(j)
    rows, key = [], []
    for k, j in enumerate(spread(g2, a.n_judge, rng), 1):
        it = items[j["id"]]
        aid = f"J{k:03d}"
        refs = [it["c"]] + [n for n in it["open_correct"] if n != it["c"]]
        rows.append({"audit_id": aid, "question": open_question(it), "reference answers": "; ".join(refs[:40]),
                     "broader group": "; ".join(it["open_family"][:6]), "answer to check": j["reply"]})
        key.append({"audit_id": aid, "item": j["id"], "cond": j["cond"], "verdict": j["verdict"],
                    "name_matching": score_open(j["reply"], it)})
    write(os.path.join(a.out, "audit_judge.csv"),
          ["audit_id", "question", "reference answers", "broader group", "answer to check", "verdict", "note"], rows)
    write(os.path.join(a.out, "audit_judge_key.csv"), list(key[0]), key)
    print(f"wrote {len(rows)} judged answers to {a.out}/audit_judge.csv")


def label3(it):
    if it["outcome"] == "answerable":
        return "named"
    if it["outcome"] == "unanswerable":
        return "silent"
    return "family-only, confirmable" if it.get("resolve_gold") else "family-only, underdetermined"


def kappa(x, y):
    n = len(x)
    if not n:
        return float("nan"), float("nan"), 0
    po = sum(p == q for p, q in zip(x, y)) / n
    cx, cy = Counter(x), Counter(y)
    pe = sum(cx[k] * cy[k] for k in cx) / (n * n)
    return 100 * po, ((po - pe) / (1 - pe) if pe < 1 else 1.0), n


def score(a):
    norm = lambda v: (v or "").strip().lower().replace("family only", "family").rstrip(".")  # noqa: E731
    norm_yn = {"yes": "y", "no": "n", "true": "y", "false": "n"}
    keys = {}
    for f in ("audit_labels_key.csv", "audit_judge_key.csv"):
        p = os.path.join(a.dir, f)
        if os.path.exists(p):
            keys.update({r["audit_id"]: r for r in csv.DictReader(open(p, encoding="utf-8"))})
    sheets = []
    for p in a.filled:
        rows = {r["audit_id"]: r for r in csv.DictReader(open(p, encoding="utf-8-sig"))}
        sheets.append((os.path.basename(p), rows))
    cols = [c for c in LABEL_COLS if c != "passages_answer"] + ["verdict"]

    def val(r, c):
        v = norm(r.get(c))
        return norm_yn.get(v, v)

    rsheets = [(os.path.basename(p), {r["audit_id"]: r for r in csv.DictReader(open(p, encoding="utf-8-sig"))})
               for p in a.resolve]
    if len(rsheets) == 2:
        (_, r1), (_, r2) = rsheets
        pairs = [(val(r1[i], "passages_answer"), val(r2[i], "passages_answer")) for i in r1
                 if i in r2 and val(r1[i], "passages_answer") and val(r2[i], "passages_answer")]
        if pairs:
            ag, k, n = kappa(*zip(*pairs))
            print(f"the two annotators, passages_answer: {n} items, agreement {ag:.1f}%, kappa {k:.2f}\n")
    print(f"{'compared':<44}{'column':<14}{'n':>5}{'agreement':>11}{'kappa':>8}")
    for name, rows in sheets:
        for c in cols:
            pairs = [(val(r, c), val(keys[i], c)) for i, r in rows.items() if i in keys and val(r, c) and c in keys[i]]
            if pairs:
                ag, k, n = kappa(*zip(*pairs))
                print(f"{name + ' against the labels':<44}{c:<14}{n:>5}{ag:>10.1f}%{k:>8.2f}")
    if len(sheets) == 2:
        (n1, r1), (n2, r2) = sheets
        for c in cols:
            pairs = [(val(r1[i], c), val(r2[i], c)) for i in r1 if i in r2 and val(r1[i], c) and val(r2[i], c)]
            if pairs:
                ag, k, n = kappa(*zip(*pairs))
                print(f"{'the two annotators':<44}{c:<14}{n:>5}{ag:>10.1f}%{k:>8.2f}")
    # human resolvability: from the passages alone, can a person pick the answer? (the letter column)
    res = defaultdict(Counter)
    for name, rows in rsheets:
        for i, r in rows.items():
            k = keys.get(i, {})
            v = val(r, "passages_answer")
            if not k.get("passages_answer") or not v:
                continue
            out = "cannot tell" if "cannot" in v or "tell" in v else ("right letter" if v == val(k, "passages_answer") else "wrong letter")
            res[(k.get("graph", ""), k.get("label", ""))][out] += 1
    if res:
        print(f"\n{'domain':<12}{'label':<32}{'answers':>8}{'right letter':>14}{'wrong letter':>14}{'cannot tell':>13}")
        for (g, lab), c in sorted(res.items()):
            n = sum(c.values())
            print(f"{g:<12}{lab:<32}{n:>8}" + "".join(f"{100 * c[x] / n:>{w}.0f}%" for x, w in
                                                         (("right letter", 13), ("wrong letter", 13), ("cannot tell", 12))))
        print("Underdetermined items that people mostly answer with the right letter carry cues beyond the family name.")
    # where an annotator and the label disagree on a state, by domain
    dis = Counter()
    for name, rows in sheets:
        for i, r in rows.items():
            k = keys.get(i, {})
            for c in ("hop1_state", "hop2_state"):
                if val(r, c) and c in k and val(r, c) != val(k, c):
                    dis[(k.get("graph", ""), c, val(k, c), val(r, c))] += 1
    if dis:
        print(f"\n{'domain':<12}{'column':<14}{'label':<10}{'annotator':<12}{'rows':>5}")
        for (g, c, lab, ann), n in sorted(dis.items(), key=lambda x: -x[1]):
            print(f"{g:<12}{c:<14}{lab:<10}{ann:<12}{n:>5}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("make")
    p.add_argument("--items", nargs="+", required=True)
    p.add_argument("--answers", default="")
    p.add_argument("--judged", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--n-items", type=int, default=150)
    p.add_argument("--n-judge", type=int, default=120)
    p.add_argument("--id-prefix", default="L", help="prefix of the audit ids (G for the VAGUE-Large spot audit)")
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("score")
    p.add_argument("--dir", required=True, help="the folder `make` wrote")
    p.add_argument("--filled", nargs="+", default=[], help="one or two filled sheets of the same kind (labels or judge)")
    p.add_argument("--resolve", nargs="+", default=[], help="filled audit_resolve.csv sheets, one per annotator")
    a = ap.parse_args()
    make(a) if a.cmd == "make" else score(a)


if __name__ == "__main__":
    main()
