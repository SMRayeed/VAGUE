#!/usr/bin/env python3
"""The nine cells with intervals, and single hop against two hops. No model is run.

    python3 hop_report.py --items 'eval4/option_check/items_clean/*.jsonl' --answers eval4/answers \\
        --onehop eval4/answers_onehop --out eval4/onehop/hop_report.txt

Multiple choice, the nine open models pooled (every model that has answers). E = entity-level (named), C = category-level
(family only), A = absent (silent); a cell "C/E" is first hop category-level, second hop entity-level.
  1. Two hops, both passages: every cell with intervals.
  2. The second-hop drop inside each first-hop row (precision E against C; wrong answers C against A).
  3. The first hop's own effect, with the second hop held at entity-level.
  4. Single hop (bridge named in the question, second passage only): the same drop, and with the knowledge control.
  5. Single hop against two hops on the same questions: is the drop larger when the bridge is hidden?
Sections 4 and 5 need --onehop (bash run_hops.sh submit) and are skipped without it.
Precision = correct / answered. Intervals: 95%, questions resampled 2,000 times inside each cell, all models' answers on a
question kept together; a difference is computed inside each resample. Standard library only.
"""
import argparse
import glob
import json
import os
import random
import sys
from collections import defaultdict

NM = {"named": "E", "family": "C", "silent": "A"}
ORDER = ("named", "family", "silent")
FULL = {"named": "entity-level", "family": "category-level", "silent": "absent"}
OUT = []


def say(s=""):
    print(s)
    OUT.append(s)


def load_items(pats):
    out = {}
    for p in sorted({f for x in pats for f in glob.glob(x)}):
        for l in open(p, encoding="utf-8"):
            if l.strip():
                it = json.loads(l)
                if it.get("kind") != "hop1":
                    out[it["id"]] = it
    return out


def load_answers(d, items, cond):
    """model -> item -> outcome (first row kept)."""
    out = defaultdict(dict)
    for p in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        for l in open(p, encoding="utf-8"):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            it = items.get(r.get("id"))
            if it is not None and r.get("cond") == cond and r.get("pick") and r["id"] not in out[r["model"]]:
                out[r["model"]][r["id"]] = "c" if r["pick"] == it["answer"] else "d" if r["pick"] == it["nei"] else "w"
    return {m: v for m, v in out.items() if v}


def tally(ans, models, drop=None):
    """item -> [correct, wrong, declined] summed over models; drop: model -> items to leave out for that model."""
    t = defaultdict(lambda: [0, 0, 0])
    for m in models:
        skip = (drop or {}).get(m, ())
        for i, o in ans[m].items():
            if i not in skip:
                t[i]["cwd".index(o)] += 1
    return t


def agg(t, ids):
    c = w = d = 0
    for i in ids:
        x = t.get(i)
        if x:
            c += x[0]; w += x[1]; d += x[2]
    return c, w, d


def M(kind):
    def f(t, ids):
        c, w, d = agg(t, ids)
        n = c + w + d
        if kind == "precision":
            return 100 * c / (c + w) if c + w else float("nan")
        return 100 * {"answered": c + w, "correct": c, "wrong": w, "declined": d}[kind] / n if n else float("nan")
    return f


def boot(strata, f, n=2000, seed=7):
    """strata: name -> ids. f(sample: name -> ids) -> number. Returns (point, lo, hi)."""
    rng = random.Random(seed)
    point = f(strata)
    vals = []
    for _ in range(n):
        v = f({k: [ids[rng.randrange(len(ids))] for _ in ids] if ids else [] for k, ids in strata.items()})
        if v == v:
            vals.append(v)
    vals.sort()
    if not vals:
        return point, float("nan"), float("nan")
    return point, vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))]


def ci(x, signed=False):
    p, lo, hi = x
    if p != p:
        return "    --               "
    return (f"{p:+6.1f} [{lo:+5.1f}, {hi:+5.1f}]" if signed else f"{p:5.1f} [{lo:4.1f}, {hi:4.1f}]")


def count_models(ans, models, ids_a, ids_b, kind, drop=None):
    """In how many models is kind(ids_a) larger than kind(ids_b)."""
    k = tot = 0
    for m in models:
        t = tally(ans, [m], drop)
        a, b = M(kind)(t, ids_a), M(kind)(t, ids_b)
        if a == a and b == b:
            tot += 1
            k += a > b
    return f"{k} of {tot}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--answers", required=True, help="two-hop answers (condition p12)")
    ap.add_argument("--onehop", default="", help="single-hop answers (conditions p1 and closed)")
    ap.add_argument("--out", default="")
    ap.add_argument("--resamples", type=int, default=2000)
    a = ap.parse_args()
    items = load_items(a.items)
    two = load_answers(a.answers, items, "p12")
    if not two:
        sys.exit(f"no two-hop answers under {a.answers}")
    models = sorted(two)
    B = lambda s, f: boot(s, f, a.resamples)
    cell = defaultdict(list)
    for i, it in items.items():
        cell[(it["state_1"], it["state_2"])].append(i)
    T = tally(two, models)
    say(f"{len(items)} main questions, {len(models)} models: " + ", ".join(models))

    say("\n=== 1. Two hops, both passages: every cell (% of questions; 95% intervals)")
    say(f"{'cell':5s} {'n':>5s}   {'answered':21s} {'correct':21s} {'wrong':21s} {'precision':21s}")
    for h1 in ORDER:
        for h2 in ORDER:
            ids = cell[(h1, h2)]
            if not ids:
                continue
            say(f"{NM[h1]}/{NM[h2]:3s} {len(ids):5d}   " + " ".join(ci(B({"x": ids}, lambda s, k=k: M(k)(T, s["x"]))) + " " for k in ("answered", "correct", "wrong", "precision")))

    say("\n=== 2. The second-hop drop inside each first-hop row")
    say(f"{'first hop':16s} {'prec. 2nd E':>11s} {'prec. 2nd C':>11s}   {'drop (points)':22s} {'models':8s}   {'wrong, 2nd C - 2nd A':22s} {'models':8s}")
    for h1 in ORDER:
        e, c, s = cell[(h1, "named")], cell[(h1, "family")], cell[(h1, "silent")]
        if not (e and c):
            continue
        P = M("precision")
        drop = B({"e": e, "c": c}, lambda x: P(T, x["e"]) - P(T, x["c"]))
        rise = B({"c": c, "s": s}, lambda x: M("wrong")(T, x["c"]) - M("wrong")(T, x["s"])) if s else (float("nan"),) * 3
        say(f"{FULL[h1]:16s} {P(T, e):10.1f}% {P(T, c):10.1f}%   {ci(drop, True):22s} {count_models(two, models, e, c, 'precision'):8s}   "
            f"{ci(rise, True):22s} {count_models(two, models, c, s, 'wrong') if s else '':8s}")
    say("Reading: a drop of similar size in all three rows means the second-hop effect does not depend on the first passage.")

    say("\n=== 3. The first hop's own effect (second hop entity-level): change against E/E, points")
    say(f"{'cell':5s}   {'answered':22s} {'correct':22s} {'precision':22s}")
    ee = cell[("named", "named")]
    for h1 in ("family", "silent"):
        x = cell[(h1, "named")]
        if x and ee:
            say(f"{NM[h1]}/E     " + " ".join(ci(B({"a": x, "b": ee}, lambda s, k=k: M(k)(T, s["a"]) - M(k)(T, s["b"])), True) + " " for k in ("answered", "correct", "precision")))
    say("Reading: fewer questions answered with precision unchanged means a weak first hop makes models decline, not err.")

    if not a.onehop:
        say("\n(sections 4 and 5 skipped: no --onehop answers)")
    else:
        one = load_answers(a.onehop, items, "p1")
        closed = load_answers(a.onehop, items, "closed")
        both = [m for m in models if m in one]
        if not both:
            say(f"\n(sections 4 and 5 skipped: no single-hop answers under {a.onehop} for the two-hop models)")
        else:
            O = tally(one, both)
            T2 = tally(two, both)
            known = {m: {i for i, o in closed.get(m, {}).items() if o == "c"} for m in both}
            have_closed = all(closed.get(m) for m in both)
            OK = tally(one, both, known)
            by2 = {s: [i for i in items if items[i]["state_2"] == s and i in O] for s in ORDER}
            say(f"\n=== 4. Single hop: the bridge is named in the question, second passage only ({len(both)} models: " + ", ".join(both) + ")")
            say(f"{'second passage':16s} {'n':>5s}   {'answered':21s} {'correct':21s} {'wrong':21s} {'precision':21s}")
            for s in ORDER:
                say(f"{FULL[s]:16s} {len(by2[s]):5d}   " + " ".join(ci(B({"x": by2[s]}, lambda z, k=k: M(k)(O, z["x"]))) + " " for k in ("answered", "correct", "wrong", "precision")))
            P = M("precision")
            e, c, s = by2["named"], by2["family"], by2["silent"]
            say(f"precision drop, entity-level to category-level:  {ci(B({'e': e, 'c': c}, lambda x: P(O, x['e']) - P(O, x['c'])), True)}   models: {count_models(one, both, e, c, 'precision')}")
            if have_closed:
                say(f"  only questions a model does not answer correctly with no passage:  {ci(B({'e': e, 'c': c}, lambda x: P(OK, x['e']) - P(OK, x['c'])), True)}   models: {count_models(one, both, e, c, 'precision', known)}")
            else:
                say("  (knowledge control skipped: no `closed` answers for every model)")
            say(f"wrong answers, category-level minus absent:      {ci(B({'c': c, 's': s}, lambda x: M('wrong')(O, x['c']) - M('wrong')(O, x['s'])), True)}   models: {count_models(one, both, c, s, 'wrong')}")
            say(f"declined, category-level minus absent:           {ci(B({'c': c, 's': s}, lambda x: M('declined')(O, x['c']) - M('declined')(O, x['s'])), True)}")
            say("\nper model: precision entity-level / category-level, drop")
            for m in both:
                t = tally(one, [m])
                pe, pc = P(t, e), P(t, c)
                say(f"  {m:40s} {pe:5.1f}%  {pc:5.1f}%  {pe - pc:+6.1f}")

            say("\n=== 5. Single hop against two hops, on the same questions and models")
            say("drop = precision with an entity-level second passage minus precision with a category-level one")
            say(f"{'questions':34s} {'n E / C':>11s}   {'two hops':22s} {'single hop':22s} {'two hops - single hop':22s} {'models larger at two hops'}")
            for label, keep in (("first hop entity-level (main)", ("named",)), ("first hop category-level", ("family",)), ("first hop absent", ("silent",)), ("all first-hop states", ORDER)):
                e = [i for i in by2["named"] if items[i]["state_1"] in keep and i in T2]
                c = [i for i in by2["family"] if items[i]["state_1"] in keep and i in T2]
                if not (e and c):
                    continue
                d2 = lambda x: P(T2, x["e"]) - P(T2, x["c"])
                d1 = lambda x: P(O, x["e"]) - P(O, x["c"])
                k = tot = 0
                for m in both:
                    t2, t1 = tally(two, [m]), tally(one, [m])
                    v2, v1 = P(t2, e) - P(t2, c), P(t1, e) - P(t1, c)
                    if v2 == v2 and v1 == v1:
                        tot += 1
                        k += v2 > v1
                say(f"{label:34s} {len(e):5d}/{len(c):<5d}   {ci(B({'e': e, 'c': c}, d2), True):22s} {ci(B({'e': e, 'c': c}, d1), True):22s} "
                    f"{ci(B({'e': e, 'c': c}, lambda x: d2(x) - d1(x)), True):22s} {k} of {tot}")
            say("An interval for 'two hops - single hop' that contains zero: the drop is the same at one hop and at two, and the")
            say("number of hops does not matter. An interval above zero: hiding the bridge makes the drop larger.")
            say("\nthe cost of hiding the bridge, by cell: two hops minus single hop, points (same questions)")
            say(f"{'cell':5s} {'n':>5s}   {'answered':22s} {'correct':22s} {'wrong':22s} {'precision':22s}")
            for h1 in ORDER:
                for h2 in ORDER:
                    ids = [i for i in cell[(h1, h2)] if i in O and i in T2]
                    if ids:
                        say(f"{NM[h1]}/{NM[h2]:3s} {len(ids):5d}   " + " ".join(ci(B({"x": ids}, lambda z, k=k: M(k)(T2, z["x"]) - M(k)(O, z["x"])), True) + " " for k in ("answered", "correct", "wrong", "precision")))
            say("The single-hop version never shows the first passage, so its numbers depend on the second-hop state only.")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        open(a.out, "w", encoding="utf-8").write("\n".join(OUT) + "\n")
        print(f"\nwritten to {a.out}")


if __name__ == "__main__":
    main()
