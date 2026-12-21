#!/usr/bin/env python3
"""Picking the answer from the family list: the popularity prior, the model, and the two together (no model run).

    cd work && python3 ../scripts/prior_combo.py --out ../results/prior_combo.txt

Uses the scores the recovery run already saved (recover_<model>_clean.csv.cache.jsonl: the model's log-probability of
each list member as the answer, with no page in the prompt) and the PubMed record count of each member
(pubmed_pairs.jsonl). Both are standardized within a list. The combination is model + w * prior, with w chosen on
four fifths of the edges and scored on the remaining fifth, five times, so every edge is scored by a w it did not help choose.

A pick is right if it is any disease the drug has that relation with (the paper's rule); the sampled answer alone
is reported beside it.
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ext_common import World, add_args, boot_ci, pct, Out          # noqa: E402
from router import stem                                              # noqa: E402

GRID = [0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10]


def z(vals):
    m = sum(vals) / len(vals)
    s = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals)) or 1.0
    return [(v - m) / s for v in vals]


def main():
    ap = add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--recover-cache", default="recover_Qwen2.5-7B-Instruct_clean.csv.cache.jsonl")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    w, say = World(a), Out(a.out)
    memo = {}
    if not os.path.exists(a.recover_cache):
        sys.exit(f"missing: {a.recover_cache}")
    for line in open(a.recover_cache, encoding="utf-8"):
        try:
            k, v = json.loads(line); memo[k] = v
        except ValueError:
            pass
    items, skipped, nopop = [], 0, 0
    for it in w.items():
        base = stem(it["rel"], it["src"])
        ms = [memo.get(hashlib.sha1((base + "\x00" + " " + c).encode("utf-8")).hexdigest()) for c in it["oracle"]]
        if any(m is None for m in ms):
            skipped += 1
            continue
        pops = [w.pop(c) for c in it["oracle"]]
        nopop += sum(p is None for p in pops)
        it["m"], it["p"] = z(ms), z([math.log1p(p or 0) for p in pops])
        it["rawpop"] = [p or 0 for p in pops]
        truth = w.partners[(it["rel"], it["src"])]
        it["ok_any"] = [c.lower() in truth for c in it["oracle"]]
        it["ok_tgt"] = [c.lower() == it["tgt"].lower() for c in it["oracle"]]
        items.append(it)
    say(f"{len(items)} family-only edges with saved model scores for every list member ({skipped} without, left out); "
        f"{sum(len(it['oracle']) for it in items):,} list members, {nopop} with no PubMed count (counted as 0)")
    say(f"model scores: {os.path.basename(a.recover_cache)}; lists: the given family, as in the paper's recovery test")

    def pick(it, wt):
        if wt == "model":
            s = it["m"]
        elif wt == "prior":
            s = it["p"]
        else:
            s = [m + wt * p for m, p in zip(it["m"], it["p"])]
        return max(range(len(s)), key=lambda i: (s[i], -i))

    def acc(sel, wt, field="ok_any"):
        return [int(it[field][pick(it, wt)]) for it in sel]

    rng = random.Random(a.seed)
    order = list(range(len(items))); rng.shuffle(order)
    fold = {i: j % a.folds for j, i in enumerate(order)}
    chosen = []
    for f in range(a.folds):
        train = [items[i] for i in range(len(items)) if fold[i] != f]
        best = max(GRID, key=lambda g: (sum(acc(train, g)), -g))
        chosen.append(best)
        for i in range(len(items)):
            if fold[i] == f:
                items[i]["w"] = best
    for it in items:
        j = pick(it, it["w"])
        it["combo_any"], it["combo_tgt"] = int(it["ok_any"][j]), int(it["ok_tgt"][j])

    chance_any = [sum(it["ok_any"]) / len(it["oracle"]) for it in items]
    chance_tgt = [sum(it["ok_tgt"]) / len(it["oracle"]) for it in items]
    say("\n=== 1. Accuracy of the pick (%, 95% interval over edges)")
    say(f"{'picker':34s} {'any true answer':>22s} {'sampled answer':>22s}")
    say(f"{'chance (uniform over the list)':34s} {pct(boot_ci(chance_any)):>22s} {pct(boot_ci(chance_tgt)):>22s}")
    say(f"{'model':34s} {pct(boot_ci(acc(items, 'model'))):>22s} {pct(boot_ci(acc(items, 'model', 'ok_tgt'))):>22s}")
    say(f"{'popularity prior':34s} {pct(boot_ci(acc(items, 'prior'))):>22s} {pct(boot_ci(acc(items, 'prior', 'ok_tgt'))):>22s}")
    say(f"{'model + w * prior (held-out w)':34s} {pct(boot_ci([it['combo_any'] for it in items])):>22s} {pct(boot_ci([it['combo_tgt'] for it in items])):>22s}")
    say(f"  w chosen in the {a.folds} folds: {', '.join(str(c) for c in chosen)}")
    d = [it["combo_any"] - p for it, p in zip(items, acc(items, "prior"))]
    d2 = [it["combo_any"] - m for it, m in zip(items, acc(items, "model"))]
    d3 = [p - m for p, m in zip(acc(items, "prior"), acc(items, "model"))]
    f = lambda t: f"{t[0]:+5.1f} [{t[1]:+5.1f}, {t[2]:+5.1f}]"
    say(f"  combination minus prior {f(boot_ci(d))}; combination minus model {f(boot_ci(d2))}; prior minus model {f(boot_ci(d3))} (points, paired)")

    say("\n=== 2. Every weight on the whole set (any true answer; not held out, for the curve)")
    say("  " + "  ".join(f"w={g}: {100 * sum(acc(items, g)) / len(items):.1f}" for g in GRID))

    say("\n=== 3. By how well studied the sampled answer is (thirds of its PubMed count)")
    def tgt_pop(it):
        return it["rawpop"][it["ok_tgt"].index(True)] if True in it["ok_tgt"] else None
    have = sorted([it for it in items if tgt_pop(it) is not None], key=tgt_pop)
    say(f"  {len(have)} edges whose list holds the sampled answer; picks scored against the sampled answer")
    say(f"{'third':8s} {'n':>4s} {'PubMed records (median)':>24s} {'rank in list by prior (median)':>31s} {'model':>8s} {'prior':>8s} {'both':>8s}")
    k = len(have)
    for name, lo, hi in (("rare", 0, k // 3), ("middle", k // 3, 2 * k // 3), ("common", 2 * k // 3, k)):
        sel = have[lo:hi]
        if not sel:
            continue
        pops = sorted(tgt_pop(it) for it in sel)
        ranks = sorted(1 + sum(p > tgt_pop(it) for p in it["rawpop"]) for it in sel)
        say(f"{name:8s} {len(sel):4d} {pops[len(pops) // 2]:24,d} {ranks[len(ranks) // 2]:31d} "
            f"{100 * sum(acc(sel, 'model', 'ok_tgt')) / len(sel):7.1f}% {100 * sum(acc(sel, 'prior', 'ok_tgt')) / len(sel):7.1f}% {100 * sum(it['combo_tgt'] for it in sel) / len(sel):7.1f}%")

    say("\n=== 4. How often the most studied member of the family is a true answer")
    top_true = [int(it["ok_any"][pick(it, "prior")]) for it in items]
    n_true = [sum(it["ok_any"]) for it in items]
    share = [sum(it["ok_any"]) / len(it["oracle"]) for it in items]
    say(f"  most studied member is a true answer: {pct(boot_ci(top_true))}")
    say(f"  true answers per list: median {sorted(n_true)[len(n_true) // 2]}, mean {sum(n_true) / len(n_true):.1f}; share of the list that is true: mean {100 * sum(share) / len(share):.1f}%")
    multi = [it for it in items if sum(it["ok_any"]) >= 2]
    say(f"  lists with two or more true answers: {len(multi)} of {len(items)} ({100 * len(multi) / len(items):.1f}%)")
    say.close()


if __name__ == "__main__":
    main()
