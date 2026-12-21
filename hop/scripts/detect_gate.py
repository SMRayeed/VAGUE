#!/usr/bin/env python3
"""Does detecting the evidence state help answers? An offline analysis on answers already on disk.

    python3 detect_gate.py --items 'eval4/items_*.jsonl' --answers eval4/answers --test detect/eval.jsonl \\
        --pred detect/pred --out detect/gate_report.txt

Rule: keep a model's answer only when the detector says the hop's passage names a candidate (three-way detectors:
"named"; two-class detectors: "sufficient"); otherwise the system declines. Nothing is run again: the nine models'
multiple-choice answers with both passages (main questions) and with the four candidates' passages (first-hop
questions) are combined with the detector's prediction for the same question.

Rows: no detector; each detector; and the labels themselves (the best any detector of these labels could do).
Columns, for the hop under test: share answered and precision when answering on entity-level, category-level and
absent evidence, the precision drop from entity-level to category-level, and over all questions the share of correct,
wrong and declined answers. Trained detectors average their seeds. Standard library only.
"""
import argparse
import glob
import json
import os
from collections import defaultdict

LABELS = ["named", "family", "silent"]


def stats(rows):
    """rows: (state, outcome) with outcome in correct / wrong / declined."""
    out = {}
    for s in LABELS:
        rs = [o for st, o in rows if st == s]
        ans = [o for o in rs if o != "declined"]
        out[s] = (len(ans) / len(rs) if rs else float("nan"), sum(o == "correct" for o in ans) / len(ans) if ans else float("nan"),
                  sum(o == "wrong" for o in rs) / len(rs) if rs else float("nan"))
    n = len(rows)
    out["all"] = tuple(sum(o == k for _s, o in rows) / n for k in ("correct", "wrong", "declined")) if n else (float("nan"),) * 3
    return out


def avg(list_of_stats):
    keys = list_of_stats[0].keys()
    return {k: tuple(sum(s[k][i] for s in list_of_stats) / len(list_of_stats) for i in range(3)) for k in keys}


def pct(x):
    return "    --" if x != x else f"{100 * x:5.1f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = {}
    for p in sorted({f for x in a.items for f in glob.glob(x)}):
        for l in open(p, encoding="utf-8"):
            it = json.loads(l)
            items[it["id"]] = it
    ex = {r["item"]: r for r in map(json.loads, open(a.test, encoding="utf-8"))}      # one example per item
    runs = defaultdict(dict)
    for p in sorted(glob.glob(os.path.join(a.pred, "*.jsonl"))):
        for l in open(p, encoding="utf-8"):
            d = json.loads(l)
            runs[d["detector"]].setdefault(d.get("seed", 0), {})[d["id"]] = d["pred"]
    answers = []                                         # (model, item, outcome)
    for p in sorted(glob.glob(os.path.join(a.answers, "*.jsonl"))):
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            it = items.get(r["id"])
            if not it or r["cond"] != ("pool" if it.get("kind") == "hop1" else "p12"):
                continue
            o = "correct" if r["pick"] == it["answer"] else ("declined" if r["pick"] == it["nei"] else "wrong")
            answers.append((r["model"], it, o))
    if not answers:
        raise SystemExit("no multiple-choice answers found")
    models = sorted({m for m, _i, _o in answers})
    names = {"trained:disjoint": "trained, no shared bridge", "trained:all": "trained, all of Large",
             "trained:wikidata": "trained, Wikidata only"}
    order = [d for d in ("trained:disjoint", "trained:all", "trained:wikidata") if d in runs] + \
            sorted(d for d in runs if d.startswith("trained[")) + \
            sorted(d for d in runs if d.startswith("llm-three:")) + sorted(d for d in runs if "-hop:" in d) + \
            sorted(d for d in runs if d.startswith(("squad2:", "llm-binary:")))
    out = [f"Detect, then decline: {len(models)} models, multiple choice. An answer is kept only when the detector says the passage names a candidate."]

    def block(title, sel, hop):
        rows_all = [(it, o) for _m, it, o in answers if sel(it)]
        state = lambda it: it["state_2"] if hop == 2 else it["state_1"]   # noqa: E731

        def gated(pred):
            rs = []
            for it, o in rows_all:
                e = ex.get(it["id"])
                p = pred(it, e) if e else None
                if p is None:
                    continue
                rs.append((state(it), o if p in ("named", "sufficient") else "declined"))
            return stats(rs) if rs else None

        out.append(f"\n=== {title}")
        out.append(f"{'detector':<36}" + "".join(f"{h:>23}" for h in ("entity: ans / prec", "category: ans / prec", "absent: ans / prec"))
                   + f"{'drop':>8}{'wrong on cat.':>15}" + f"{'all: correct / wrong / declined':>36}")
        lines = [("no detector", gated(lambda it, e: "named"))]
        for d in order:
            ss = [gated(lambda it, e, pr=pr: pr.get(e["id"])) for pr in runs[d].values()]
            ss = [s for s in ss if s]
            if ss:
                lines.append((names.get(d, d), avg(ss)))
        lines.append(("the labels themselves", gated(lambda it, e: e["label"])))
        for name, s in lines:
            if not s:
                continue
            drop = s["named"][1] - s["family"][1]
            cells = "".join(f"{pct(s[k][0]) + ' / ' + pct(s[k][1]):>23}" for k in LABELS)
            out.append(f"{name[:35]:<36}{cells}{('   --' if drop != drop else f'{100 * drop:+.1f}'):>8}{pct(s['family'][2]):>15}"
                       f"{pct(s['all'][0]) + ' / ' + pct(s['all'][1]) + ' / ' + pct(s['all'][2]):>36}")

    block("Second hop: main questions, both passages, first hop entity-level (the paper's main comparison)",
          lambda it: it.get("kind") != "hop1" and it["state_1"] == "named", 2)
    block("Second hop: all main questions, both passages", lambda it: it.get("kind") != "hop1", 2)
    block("First hop: first-hop questions, four candidates' passages", lambda it: it.get("kind") == "hop1", 1)
    out.append("\nans: share of questions answered rather than declined. prec: precision among answered. drop: entity precision minus "
               "category precision. wrong on cat.: wrong answers on category-level questions.")
    text = "\n".join(out)
    print(text)
    open(a.out, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
