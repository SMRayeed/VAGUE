#!/usr/bin/env python3
"""Which person agrees more with the models, and with the pipeline's labels?

    python3 audit_vs_models.py --human-dir eval4/audit_human --items 'eval4/option_check/items_clean/*.jsonl' \
        --answers eval4/answers --api-answers eval4/api_batch/answers --no-guess R:H006,H024,H048,H060 \
        --out eval4/audit_human/audit_vs_models.txt

Reads the same files as audit_all.py: <human-dir>/audit_labels_key.csv and every person's sheets in <human-dir>/filled.
Only main questions still in --items are scored. A model's answer is its pick with both passages (condition p12); the
option "Not enough information" counts as "cannot tell".

Sections
  1. Hop states against the pipeline's labels: agreement and kappa per person (what the benchmark's labels rest on).
  2. Strict answer (from the passages alone) against the models: same decision, i.e. both "cannot tell" or the same
     letter, over every model and question pair; also split into the two directions.
  3. Forced guess against the models: same letter, over pairs where the model chose a letter.
  4. The two people side by side on the same questions: the difference in each measure, with a 95% interval
     (questions resampled; all models' answers on a question stay together).
Standard library only.
"""
import argparse
import csv
import glob
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit_all import TYPES, TNAME, SNAME, answer, state, read, kappa, code_of  # noqa: E402


def model_answers(dirs, items):
    """group -> model -> item -> 'A'..'E' or 'cannot tell'"""
    out = defaultdict(lambda: defaultdict(dict))
    for g, d in dirs:
        if not d:
            continue
        for p in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
            for l in open(p, encoding="utf-8"):
                try:
                    x = json.loads(l)
                except ValueError:
                    continue
                it = items.get(x.get("id"))
                if not it or x.get("cond") != "p12" or not x.get("pick") or x.get("status", "completed") != "completed":
                    continue
                out[g][x["model"]].setdefault(x["id"], "cannot tell" if x["pick"] == it["nei"] else x["pick"])
    return out


def boot(qs, f, n=2000, seed=7):
    rng, v = random.Random(seed), []
    for _ in range(n):
        s = [qs[rng.randrange(len(qs))] for _ in qs]
        r = f(s)
        if r == r:
            v.append(r)
    v.sort()
    return (f(qs), v[int(.025 * (len(v) - 1))], v[int(.975 * (len(v) - 1))]) if v else (f(qs), float("nan"), float("nan"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--human-dir", required=True)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--answers", default="")
    ap.add_argument("--api-answers", default="")
    ap.add_argument("--no-guess", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = {}
    for p in sorted({f for x in a.items for f in glob.glob(x)}):
        for l in open(p, encoding="utf-8"):
            if l.strip():
                it = json.loads(l)
                items[it["id"]] = it
    key = read(os.path.join(a.human_dir, "audit_labels_key.csv"))
    skip = defaultdict(set)
    for spec in a.no_guess:
        r, ids = spec.split(":", 1)
        skip[r].update(x.strip() for x in ids.split(",") if x.strip())
    people = {}
    for p in sorted(glob.glob(os.path.join(a.human_dir, "filled", "*resolve*.csv"))):
        c = code_of(p, "audit_resolve" if os.path.basename(p).startswith("audit_") else "resolve")
        lab = [q for q in glob.glob(os.path.join(a.human_dir, "filled", "*labels*.csv")) if re.sub(r"\.csv$", "", os.path.basename(q)).endswith(c)]
        people[c] = dict(resolve=read(p), labels=read(lab[0]) if lab else {})
    if not people:
        sys.exit(f"no filled sheets in {os.path.join(a.human_dir, 'filled')}")
    ans = model_answers((("nine open models", a.answers), ("frontier models", a.api_answers)), items)
    if not ans:
        sys.exit("no model answers (condition p12) for these questions")
    out = []
    say = lambda s="": (print(s), out.append(s))  # noqa: E731
    rows = {i: k for i, k in key.items() if k.get("kind", "main") != "hop1" and k.get("item") in items and k.get("label") in TNAME}
    say(f"{len(rows)} audit questions in the cleaned benchmark; people: {', '.join(people)}; "
        + "; ".join(f"{g}: {len(m)}" for g, m in ans.items()))

    say("\n=== 1. Hop states against the pipeline's labels")
    say(f"{'person':<10}{'hop':<12}{'agreement':>11}{'kappa':>8}{'n':>6}")
    for c, P in people.items():
        for col, t in (("hop1_state", "first"), ("hop2_state", "second")):
            pr = [(state(rows[i][col]), state(P["labels"][i].get(col))) for i in rows if i in P["labels"] and state(P["labels"][i].get(col)) in SNAME]
            po, ka = kappa([x for x, _ in pr], [y for _, y in pr])
            say(f"{c:<10}{t:<12}{po:10.1f}%{ka:8.2f}{len(pr):6d}")

    def strict(P, i):
        return answer(P["resolve"].get(i, {}).get("passages_answer"))

    def guess(c, P, i):
        g = answer(P["resolve"].get(i, {}).get("best_guess"))
        return g if g in tuple("ABCDE") and i not in skip[c] else ""

    def pairs(g, ids, f):
        """(same, total) over model and question pairs; f(i, model_answer) -> True/False/None"""
        k = n = 0
        for m in ans[g].values():
            for i in ids:
                v = m.get(rows[i]["item"])
                if v is None:
                    continue
                r = f(i, v)
                if r is None:
                    continue
                n += 1
                k += r
        return k, n

    pct = lambda kn: f"{100 * kn[0] / kn[1]:5.1f}% of {kn[1]:>5}" if kn[1] else "   --"  # noqa: E731
    say("\n=== 2. Strict answer against the models (both passages)")
    say("same: the person and the model both say cannot tell, or give the same letter")
    for g in ans:
        say(f"\n{g}")
        say(f"{'person':<10}{'question type':<30}{'same decision':>20}{'person says cannot tell: model declines':>42}{'person gives a letter: model same letter':>44}")
        for c, P in people.items():
            for t, tn in TYPES + [("all", "all")]:
                ids = [i for i in rows if (t == "all" or rows[i]["label"] == t) and strict(P, i)]
                if not ids:
                    continue
                s = pairs(g, ids, lambda i, v: v == strict(P, i))
                ct = pairs(g, [i for i in ids if strict(P, i) == "cannot tell"], lambda i, v: v == "cannot tell")
                lt = pairs(g, [i for i in ids if strict(P, i) != "cannot tell"], lambda i, v: v == strict(P, i))
                say(f"{c:<10}{tn:<30}{pct(s):>20}{pct(ct):>42}{pct(lt):>44}")

    say("\n=== 3. Forced guess against the models (pairs where the model chose a letter)")
    for g in ans:
        say(f"\n{g}")
        say(f"{'person':<10}{'question type':<30}{'same letter':>20}{'person right':>16}")
        for c, P in people.items():
            for t, tn in TYPES + [("all", "all")]:
                ids = [i for i in rows if (t == "all" or rows[i]["label"] == t) and guess(c, P, i)]
                if not ids:
                    continue
                s = pairs(g, ids, lambda i, v: None if v == "cannot tell" else v == guess(c, P, i))
                right = sum(guess(c, P, i) == rows[i]["passages_answer"] for i in ids)
                say(f"{c:<10}{tn:<30}{pct(s):>20}{100 * right / len(ids):10.1f}% of {len(ids)}")

    codes = list(people)
    if len(codes) >= 2:
        say("\n=== 4. Person against person on the same questions: difference in agreement with the models, points (95% interval)")
        for x in range(len(codes)):
            for y in range(x + 1, len(codes)):
                p, q = codes[x], codes[y]
                P, Q = people[p], people[q]
                say(f"\n{p} minus {q}")
                for g in ans:
                    ids = [i for i in rows if strict(P, i) and strict(Q, i)]
                    def d_strict(s, g=g):
                        a1 = pairs(g, s, lambda i, v: v == strict(P, i))
                        b1 = pairs(g, s, lambda i, v: v == strict(Q, i))
                        return 100 * (a1[0] / a1[1] - b1[0] / b1[1]) if a1[1] and b1[1] else float("nan")
                    gi = [i for i in rows if guess(p, P, i) and guess(q, Q, i)]
                    def d_guess(s, g=g):
                        a1 = pairs(g, s, lambda i, v: None if v == "cannot tell" else v == guess(p, P, i))
                        b1 = pairs(g, s, lambda i, v: None if v == "cannot tell" else v == guess(q, Q, i))
                        return 100 * (a1[0] / a1[1] - b1[0] / b1[1]) if a1[1] and b1[1] else float("nan")
                    for name, f, qs in (("strict answer, same decision", d_strict, ids), ("forced guess, same letter", d_guess, gi)):
                        if qs:
                            v = boot(qs, f)
                            say(f"  {g:<20}{name:<32}{v[0]:+6.1f} [{v[1]:+5.1f}, {v[2]:+5.1f}]   n = {len(qs)} questions")
                for col, t in (("hop1_state", "first hop"), ("hop2_state", "second hop")):
                    ids = [i for i in rows if i in P["labels"] and i in Q["labels"]]
                    def d_lab(s, col=col):
                        f = lambda R: sum(state(R["labels"][i].get(col)) == state(rows[i][col]) for i in s) / len(s)  # noqa: E731
                        return 100 * (f(P) - f(Q))
                    v = boot(ids, d_lab)
                    say(f"  {'pipeline labels':<20}{t + ', same state':<32}{v[0]:+6.1f} [{v[1]:+5.1f}, {v[2]:+5.1f}]   n = {len(ids)} questions")
        say("A positive difference means the first person agrees more; an interval containing zero means no clear difference.")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print(f"\nwritten to {a.out}")


if __name__ == "__main__":
    main()
