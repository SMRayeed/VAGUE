#!/usr/bin/env python3
"""Three hops: the final-hop drop, the earlier hops, and the same final hop at one, two and three hops.

    python3 hop3_report.py --items3 eval4/threehop/items_threehop.jsonl --answers3 eval4/answers_threehop \\
        --items 'eval4/option_check/items_clean/*.jsonl' --answers eval4/answers --onehop eval4/answers_onehop \\
        --out eval4/threehop/hop3_report.txt

Multiple choice, every model with three-hop answers pooled. E = entity-level, C = category-level, A = absent.
  1. Three hops, by the state of the final hop: the drop, and wrong answers on category-level against absent.
  2. The earlier hops: with the final hop fixed, how answering and precision change as earlier hops weaken.
  3. The same final hops at one, two and three hops: the drop at each length and the differences.
Intervals: 95%, final hops resampled 2,000 times (all chains that end in a final hop, and all models' answers, kept
together). Standard library only.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hop_report as H  # noqa: E402

FULL = H.FULL
ORDER = H.ORDER


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items3", required=True)
    ap.add_argument("--answers3", required=True)
    ap.add_argument("--items", nargs="+", default=[])
    ap.add_argument("--answers", default="")
    ap.add_argument("--onehop", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--resamples", type=int, default=2000)
    a = ap.parse_args()
    say = H.say
    it3 = {}
    for l in open(a.items3, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            it3[r["id"]] = r
    a3 = H.load_answers(a.answers3, it3, "pool")
    if not a3:
        sys.exit(f"no three-hop answers under {a.answers3}")
    models = sorted(a3)
    T3 = H.tally(a3, models)
    by_y = defaultdict(list)
    for i, r in it3.items():
        if i in T3:
            by_y[r["y_id"]].append(i)
    ystate = {y: it3[ids[0]]["state_3"] for y, ids in by_y.items()}
    P, W, AN, CO = H.M("precision"), H.M("wrong"), H.M("answered"), H.M("correct")
    B = lambda s, f: H.boot(s, f, a.resamples)

    def exp(ys, keep=None):   # final hops -> their three-hop questions
        return [i for y in ys for i in by_y[y] if keep is None or keep(it3[i])]

    Y = {s: [y for y in by_y if ystate[y] == s] for s in ORDER}
    say(f"{sum(len(v) for v in by_y.values())} three-hop questions over {len(by_y)} final hops, {len(models)} models: " + ", ".join(models))

    say("\n=== 1. Three hops, all three passages: by the state of the final hop (% of questions)")
    say(f"{'final hop':16s} {'chains':>6s} {'final hops':>10s}   {'answered':21s} {'correct':21s} {'wrong':21s} {'precision':21s}")
    for s in ORDER:
        if Y[s]:
            say(f"{FULL[s]:16s} {len(exp(Y[s])):6d} {len(Y[s]):10d}   " + " ".join(H.ci(B({"y": Y[s]}, lambda z, k=k: H.M(k)(T3, exp(z["y"])))) + " " for k in ("answered", "correct", "wrong", "precision")))
    e, c, s_ = Y["named"], Y["family"], Y["silent"]
    if e and c:
        say(f"precision drop, entity-level to category-level final hop:  {H.ci(B({'e': e, 'c': c}, lambda z: P(T3, exp(z['e'])) - P(T3, exp(z['c']))), True)}   models: {H.count_models(a3, models, exp(e), exp(c), 'precision')}")
    if c and s_:
        say(f"wrong answers, category-level minus absent final hop:      {H.ci(B({'c': c, 's': s_}, lambda z: W(T3, exp(z['c'])) - W(T3, exp(z['s']))), True)}   models: {H.count_models(a3, models, exp(c), exp(s_), 'wrong')}")

    say("\n=== 2. The earlier hops, with the final hop fixed")
    say("earlier hops not entity-level = how many of hop 1 and hop 2 are category-level or absent")
    say(f"{'final hop':16s} {'weak earlier':>12s} {'chains':>6s}   {'answered':21s} {'correct':21s} {'wrong':21s} {'precision':21s}")
    for s in ("named", "family"):
        for k in (0, 1, 2):
            keep = lambda r, k=k: sum(x != "named" for x in (r["state_1"], r["state_2"])) == k
            ys = [y for y in Y[s] if exp([y], keep)]
            if ys:
                say(f"{FULL[s]:16s} {k:12d} {len(exp(ys, keep)):6d}   " + " ".join(H.ci(B({"y": ys}, lambda z, m=m, keep=keep: H.M(m)(T3, exp(z["y"], keep)))) + " " for m in ("answered", "correct", "wrong", "precision")))
    say("the drop at the final hop, by the state of the earlier hops")
    for label, keep in (("both earlier hops entity-level", lambda r: r["state_1"] == "named" and r["state_2"] == "named"),
                        ("at least one earlier hop weak", lambda r: not (r["state_1"] == "named" and r["state_2"] == "named"))):
        ee, cc = [y for y in e if exp([y], keep)], [y for y in c if exp([y], keep)]
        if ee and cc:
            say(f"  {label:34s} n {len(exp(ee, keep)):4d}/{len(exp(cc, keep)):<4d}  {H.ci(B({'e': ee, 'c': cc}, lambda z, keep=keep: P(T3, exp(z['e'], keep)) - P(T3, exp(z['c'], keep))), True)}")

    if not (a.items and a.answers):
        say("\n(section 3 skipped: give --items and --answers for the two-hop answers, and --onehop for the single-hop ones)")
    else:
        items = H.load_items(a.items)
        two = H.load_answers(a.answers, items, "p12")
        one = H.load_answers(a.onehop, items, "p1") if a.onehop else {}
        say("\n=== 3. The same final hops at one, two and three hops (same models)")
        say("drop = precision with an entity-level final passage minus precision with a category-level one")
        for label, keep3, keep2 in (("all chains", None, None),
                                    ("every earlier hop entity-level", lambda r: r["state_1"] == "named" and r["state_2"] == "named", lambda r: r["state_1"] == "named")):
            m2 = [m for m in models if m in two]
            m1 = [m for m in m2 if m in one]
            if not m2:
                continue
            T3m, T2 = H.tally(a3, m2), H.tally(two, m2)
            ee = [y for y in e if y in T2 and exp([y], keep3) and (keep2 is None or keep2(items[y]))]
            cc = [y for y in c if y in T2 and exp([y], keep3) and (keep2 is None or keep2(items[y]))]
            if not (ee and cc):
                continue
            d3 = lambda z: P(T3m, exp(z["e"], keep3)) - P(T3m, exp(z["c"], keep3))
            d2 = lambda z: P(T2, z["e"]) - P(T2, z["c"])
            say(f"\n{label}: {len(ee)} entity-level and {len(cc)} category-level final hops, {len(m2)} models")
            say(f"  {'':22s} {'prec. E':>8s} {'prec. C':>8s}   {'drop':22s} {'answered E':>10s} {'answered C':>10s}")
            S = {"e": ee, "c": cc}
            if m1:
                T1 = H.tally(one, m1)
                d1 = lambda z: P(T1, z["e"]) - P(T1, z["c"])
                say(f"  {'one hop':22s} {P(T1, ee):7.1f}% {P(T1, cc):7.1f}%   {H.ci(B(S, d1), True):22s} {AN(T1, ee):9.1f}% {AN(T1, cc):9.1f}%")
            say(f"  {'two hops':22s} {P(T2, ee):7.1f}% {P(T2, cc):7.1f}%   {H.ci(B(S, d2), True):22s} {AN(T2, ee):9.1f}% {AN(T2, cc):9.1f}%")
            say(f"  {'three hops':22s} {P(T3m, exp(ee, keep3)):7.1f}% {P(T3m, exp(cc, keep3)):7.1f}%   {H.ci(B(S, d3), True):22s} {AN(T3m, exp(ee, keep3)):9.1f}% {AN(T3m, exp(cc, keep3)):9.1f}%")
            say(f"  three hops - two hops, drop:      {H.ci(B(S, lambda z: d3(z) - d2(z)), True)}")
            say(f"  three hops - two hops, answered (entity-level final hop):  {H.ci(B({'e': ee}, lambda z: AN(T3m, exp(z['e'], keep3)) - AN(T2, z['e'])), True)}")
            say(f"  three hops - two hops, correct (entity-level final hop):   {H.ci(B({'e': ee}, lambda z: CO(T3m, exp(z['e'], keep3)) - CO(T2, z['e'])), True)}")
        say("\nReading: a 'three hops - two hops' drop interval that contains zero means the final-hop effect is the same at three hops.")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        open(a.out, "w", encoding="utf-8").write("\n".join(H.OUT) + "\n")
        print(f"\nwritten to {a.out}")


if __name__ == "__main__":
    main()
