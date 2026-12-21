#!/usr/bin/env python3
"""Closed models (run_api.sh) beside the open models: the paper's main measures, one row per model and effort.

    python3 api_report.py --items 'eval4/items_*.jsonl' --answers eval4/api_batch/answers --open-answers eval4/answers \\
        --out eval4/api_batch/api_report.txt

1. Second hop, both passages, first hop entity-level: precision when the second passage is entity-level and when it
   is category-level, the drop with a 95% interval (questions resampled, 1,000 times), the share of category-level
   questions answered, and wrong answers and declines on category-level against absent text.
2. The same drop on questions the model does not answer correctly with no passage (knowledge control).
3. The drop by domain.
4. First hop, five passages: precision when the first passage names the bridge and when it names only its category.
5. Reasoning: output and reasoning tokens by second-hop state, the share of answers with no reasoning, and the drop
   on answers that did reason.
6. Answers with no letter (a parsing check).
The open models' rows (--open-answers, pooled over the nine models) are printed for comparison. Standard library only.
"""
import argparse
import glob
import json
import os
import random
from collections import defaultdict


def outcome(it, pick):
    return "correct" if pick == it["answer"] else ("declined" if pick == it["nei"] else "wrong")


def prec(rs):
    a = [r for r in rs if r != "declined"]
    return sum(r == "correct" for r in a) / len(a) if a else float("nan")


def boot(a, b, n=1000, seed=0):
    rng = random.Random(seed)
    d = []
    for _ in range(n):
        x = prec([a[rng.randrange(len(a))] for _ in a]) if a else float("nan")
        y = prec([b[rng.randrange(len(b))] for _ in b]) if b else float("nan")
        if x == x and y == y:
            d.append(x - y)
    d.sort()
    return (d[int(0.025 * len(d))], d[int(0.975 * len(d)) - 1]) if d else (float("nan"), float("nan"))


def pct(x):
    return "    --" if x != x else f"{100 * x:5.1f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--open-answers", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = {}
    for p in sorted({f for x in a.items for f in glob.glob(x)}):
        for l in open(p, encoding="utf-8"):
            if l.strip():
                it = json.loads(l)
                items[it["id"]] = it
    ans = defaultdict(dict)                       # (model, cond) -> id -> record
    for d, tag in ((a.answers, ""), (a.open_answers, "open")):
        if not d:
            continue
        for p in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
            for l in open(p, encoding="utf-8"):
                r = json.loads(l)
                if r["id"] not in items or r["cond"].startswith("open_"):
                    continue
                if not tag and (not r.get("pick") or r.get("status", "completed") != "completed"):
                    continue                     # no letter, a refusal or a cut-off answer: missing, counted in section 6
                m = "open models (9, pooled)" if tag else r["model"]
                key = (m, r["cond"]) if not tag else (m, r["cond"])
                ans[key][(r["id"], r["model"]) if tag else r["id"]] = r
    models = sorted({m for m, _c in ans if not m.startswith("open models")}) + \
        sorted({m for m, _c in ans if m.startswith("open models")})
    item_of = lambda k: items[k[0] if isinstance(k, tuple) else k]  # noqa: E731
    out = []

    def sel(m, cond, pred):
        return [(item_of(k), r) for k, r in ans.get((m, cond), {}).items() if pred(item_of(k))]

    def known(m):
        return {(k if not isinstance(k, tuple) else k) for k, r in ans.get((m, "closed"), {}).items()
                if r.get("pick") == item_of(k)["answer"]}

    out.append("=== 1. Second hop, both passages, first hop entity-level (precision when answering, %)")
    out.append(f"{'model':<28}{'entity':>8}{'category':>10}{'drop':>8}{'95% interval':>16}{'cat. answered':>15}"
               f"{'wrong cat.':>12}{'wrong abs.':>12}{'gap':>7}{'declined cat.':>15}{'declined abs.':>15}{'n':>7}")
    for m in models:
        rows = sel(m, "p12", lambda it: it.get("kind") != "hop1" and it["state_1"] == "named")
        by = defaultdict(list)
        for it, r in rows:
            by[it["state_2"]].append(outcome(it, r.get("pick", "")))
        E, C, A = by["named"], by["family"], by["silent"]
        if not E or not C:
            continue
        lo, hi = boot(E, C)
        w = lambda xs: sum(x == "wrong" for x in xs) / len(xs) if xs else float("nan")  # noqa: E731
        dcl = lambda xs: sum(x == "declined" for x in xs) / len(xs) if xs else float("nan")  # noqa: E731
        out.append(f"{m:<28}{pct(prec(E)):>8}{pct(prec(C)):>10}{pct(prec(E) - prec(C)):>8}{f'{100 * lo:.1f} to {100 * hi:.1f}':>16}"
                   f"{pct(1 - dcl(C)):>15}{pct(w(C)):>12}{pct(w(A)):>12}{pct(w(C) - w(A)):>7}{pct(dcl(C)):>15}{pct(dcl(A)):>15}{len(rows):>7}")

    out.append("\n=== 2. Knowledge control: the same drop on questions the model does not answer correctly with no passage")
    out.append(f"{'model':<28}{'known with no passage':>23}{'entity':>8}{'category':>10}{'drop':>8}{'95% interval':>16}")
    for m in models:
        kn = known(m)
        rows = sel(m, "p12", lambda it: it.get("kind") != "hop1" and it["state_1"] == "named")
        n_closed = len(ans.get((m, "closed"), {}))
        by = defaultdict(list)
        for (it, r), k in zip(rows, [k for k, r in ans.get((m, "p12"), {}).items()
                                     if item_of(k).get("kind") != "hop1" and item_of(k)["state_1"] == "named"]):
            if k not in kn:
                by[it["state_2"]].append(outcome(it, r.get("pick", "")))
        E, C = by["named"], by["family"]
        if not E or not C or not n_closed:
            continue
        lo, hi = boot(E, C)
        out.append(f"{m:<28}{f'{100 * len(kn) / n_closed:.1f}%':>23}{pct(prec(E)):>8}{pct(prec(C)):>10}{pct(prec(E) - prec(C)):>8}"
                   f"{f'{100 * lo:.1f} to {100 * hi:.1f}':>16}")

    out.append("\n=== 3. Drop by domain (points; second hop, both passages, first hop entity-level)")
    graphs = sorted({it["graph"] for it in items.values()})
    out.append(f"{'model':<28}" + "".join(f"{g:>12}" for g in graphs))
    for m in models:
        cells = []
        for g in graphs:
            rows = sel(m, "p12", lambda it, g=g: it.get("kind") != "hop1" and it["state_1"] == "named" and it["graph"] == g)
            E = [outcome(it, r.get("pick", "")) for it, r in rows if it["state_2"] == "named"]
            C = [outcome(it, r.get("pick", "")) for it, r in rows if it["state_2"] == "family"]
            cells.append(pct(prec(E) - prec(C)) if E and C else "    --")
        out.append(f"{m:<28}" + "".join(f"{c:>12}" for c in cells))

    out.append("\n=== 4. First hop, five passages (precision when answering, %)")
    out.append(f"{'model':<28}{'entity':>8}{'category':>10}{'drop':>8}{'95% interval':>16}{'n':>7}")
    for m in models:
        rows = sel(m, "pool", lambda it: it.get("kind") == "hop1")
        E = [outcome(it, r.get("pick", "")) for it, r in rows if it["state_1"] == "named"]
        C = [outcome(it, r.get("pick", "")) for it, r in rows if it["state_1"] == "family"]
        if E and C:
            lo, hi = boot(E, C)
            out.append(f"{m:<28}{pct(prec(E)):>8}{pct(prec(C)):>10}{pct(prec(E) - prec(C)):>8}{f'{100 * lo:.1f} to {100 * hi:.1f}':>16}{len(rows):>7}")

    out.append("\n=== 5. Reasoning, second hop, both passages, first hop entity-level")
    out.append(f"{'model':<28}{'mean reasoning tokens: entity':>31}{'category':>10}{'absent':>8}{'no reasoning':>14}"
               f"{'drop, answers that reasoned':>29}{'n':>6}")
    for m in models:
        if m.startswith("open models"):
            continue
        rows = sel(m, "p12", lambda it: it.get("kind") != "hop1" and it["state_1"] == "named")
        if not rows or not any("reasoning" in r for _it, r in rows):
            continue
        mean = lambda st: sum(r.get("reasoning", 0) for it, r in rows if it["state_2"] == st) / max(1, sum(it["state_2"] == st for it, _r in rows))  # noqa: E731
        zero = sum(r.get("reasoning", 0) == 0 for _it, r in rows) / len(rows)
        E = [outcome(it, r.get("pick", "")) for it, r in rows if it["state_2"] == "named" and r.get("reasoning", 0) > 0]
        C = [outcome(it, r.get("pick", "")) for it, r in rows if it["state_2"] == "family" and r.get("reasoning", 0) > 0]
        dr = pct(prec(E) - prec(C)) if E and C else "    --"
        out.append(f"{m:<28}{mean('named'):>31.0f}{mean('family'):>10.0f}{mean('silent'):>8.0f}{f'{100 * zero:.0f}%':>14}{dr:>29}{len(C):>6}")

    out.append("\n=== 6. Multiple-choice answers left out as missing: no letter, a refusal, or cut off at the token limit")
    miss = defaultdict(lambda: [0, 0, 0, 0])
    for p in sorted(glob.glob(os.path.join(a.answers, "*.jsonl"))):
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            if r["cond"].startswith("open_") or r["id"] not in items:
                continue
            c = miss[r["model"]]
            c[0] += 1
            st = r.get("status", "completed")
            c[1] += st == "refusal"
            c[2] += st not in ("completed", "refusal")
            c[3] += st == "completed" and not r.get("pick")
    out.append(f"{'model':<28}{'answers':>9}{'refusals':>10}{'cut off':>9}{'no letter':>11}")
    for m in sorted(miss):
        c = miss[m]
        out.append(f"{m:<28}{c[0]:>9,}{c[1]:>10}{c[2]:>9}{c[3]:>11}")
    out.append("\nn: questions in the comparison. gap: wrong answers on category-level minus absent text (points). "
               "Intervals resample questions; the open models' row pools nine models.")
    text = "\n".join(out)
    print(text)
    open(a.out, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
