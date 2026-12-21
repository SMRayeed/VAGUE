#!/usr/bin/env python3
"""One table per measurement of VAGUE-Page, per model and pooled per group of models.

    python3 vp_summary.py --group main=TAG,TAG,... --group big=TAG,... --group orig=TAG,... \
        --primekg work --globi globi/work --gran main=results/vp/granularity_answers_main.csv ... \
        --out results/vp/summary.txt

Sections
  1  Multiple choice, precision with the page: named against family-only pages, and the drop.
  2  Multiple choice, the page effect (with the page minus without it) on family-only against silent pages,
     on questions whose distractors are all siblings: declines and wrong answers. This is the measure the
     paper reports (13.8 and 7.7 points for the three 7B to 8B models in PrimeKG).
  3  The counterfactual edit: the same named questions with the answer's name replaced by its category,
     against the sentence removed. Declines and wrong answers.
  4  Open-ended answers on PrimeKG, with the page, placed in MONDO by granularity.py: family-only against
     silent pages.

Pooled rows average each question over the models of the group that answered it; intervals are 95% bootstrap
intervals over questions (2,000 resamples, each page type resampled on its own). Standard library only.
"""
import argparse
import csv
import os
import random
from collections import defaultdict

B = 2000


def read(path, cond=None):
    if not os.path.exists(path):
        return None
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    return [r for r in rows if cond is None or r.get("condition") == cond] or None


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def boot_diff(a, b, seed=0):
    """a, b: per-question values; returns mean(a) - mean(b) with a percentile interval."""
    if not a or not b:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    d = []
    for _ in range(B):
        ra = [a[rng.randrange(len(a))] for _ in a]
        rb = [b[rng.randrange(len(b))] for _ in b]
        d.append(mean(ra) - mean(rb))
    d.sort()
    return mean(a) - mean(b), d[int(0.025 * B)], d[int(0.975 * B) - 1]


def boot_ratio_diff(a, b, seed=0):
    """Precision: a and b are lists of (correct, answered) per question; returns prec(a) - prec(b)."""
    def prec(x):
        n = sum(t[1] for t in x)
        return 100 * sum(t[0] for t in x) / n if n else float("nan")
    if not a or not b:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    d = []
    for _ in range(B):
        d.append(prec([a[rng.randrange(len(a))] for _ in a]) - prec([b[rng.randrange(len(b))] for _ in b]))
    d = sorted(x for x in d if x == x)
    return prec(a) - prec(b), d[int(0.025 * len(d))], d[int(0.975 * len(d)) - 1]


def fmt(t, sign=True):
    m, lo, hi = t
    if m != m:
        return "--"
    s = f"{m:+.1f}" if sign else f"{m:.1f}"
    if lo != lo:
        return s
    return f"{s} ({lo:+.1f} to {hi:+.1f})" if sign else f"{s} ({lo:.1f} to {hi:.1f})"


def all_sib(r):
    return int(r["n_sibling"]) >= int(r["n_options"]) - 2


# ---------------------------------------------------------------- 1 and 2: multiple choice
def mc_tables(groups, d, domain, say):
    per_model = {}
    for name, tags in groups:
        for t in tags:
            if t in per_model:
                continue
            rows = read(os.path.join(d, f"abstain_{t}_clean.csv"))
            if rows:
                per_model[t] = rows
    if not per_model:
        say(f"\n{domain}: no multiple-choice output yet\n")
        return
    say(f"\n=== 1. {domain}, multiple choice with the page: precision among answered questions (%)")
    say(f"{'model':40s} {'named':>7s} {'family-only':>12s} {'drop':>7s} {'answered, family-only':>22s}")
    for name, tags in groups:
        q = {"named": defaultdict(list), "category": defaultdict(list)}
        for t in tags:
            rows = per_model.get(t)
            if not rows:
                continue
            res = {}
            for band in ("named", "category"):
                x = [r for r in rows if r["condition"] == "passage" and r["group"] == band]
                c = sum(r["outcome"] == "correct" for r in x)
                w = sum(r["outcome"] == "wrong" for r in x)
                res[band] = (100 * c / max(1, c + w), 100 * (c + w) / max(1, len(x)))
                for r in x:
                    q[band][r["id"]].append((r["outcome"] == "correct", r["outcome"] != "abstain"))
            say(f"  {t:38s} {res['named'][0]:7.1f} {res['category'][0]:12.1f} {res['named'][0] - res['category'][0]:7.1f} "
                f"{res['category'][1]:22.1f}")
        if any(q[b] for b in q):
            pa = [(sum(c for c, _ in v) / len(v), sum(a for _, a in v) / len(v)) for v in q["named"].values()]
            pb = [(sum(c for c, _ in v) / len(v), sum(a for _, a in v) / len(v)) for v in q["category"].values()]
            n_m = len({t for t in tags if t in per_model})
            say(f"  {'POOLED ' + name + f' ({n_m} models)':38s}  drop {fmt(boot_ratio_diff(pa, pb), sign=False)}")
    say(f"\n=== 2. {domain}, page effect (with minus without the page), family-only minus silent, all-sibling questions")
    say(f"{'model':40s} {'declines':>26s} {'wrong answers':>26s}")
    for name, tags in groups:
        eff = {o: {"category": defaultdict(list), "silent": defaultdict(list)} for o in ("abstain", "wrong")}
        for t in tags:
            rows = per_model.get(t)
            if not rows:
                continue
            by, grp = defaultdict(dict), {}
            for r in rows:
                if all_sib(r):
                    by[r["id"]][r["condition"]] = r["outcome"]
                    grp[r["id"]] = r["group"]
            line = []
            for o in ("abstain", "wrong"):
                vals = {}
                for band in ("category", "silent"):
                    v = [100 * ((dd["passage"] == o) - (dd["closed"] == o)) for i, dd in by.items()
                         if grp[i] == band and "passage" in dd and "closed" in dd]
                    vals[band] = mean(v)
                    for i, dd in by.items():
                        if grp[i] == band and "passage" in dd and "closed" in dd:
                            eff[o][band][i].append(100 * ((dd["passage"] == o) - (dd["closed"] == o)))
                line.append(vals["category"] - vals["silent"])
            say(f"  {t:38s} {line[0]:+26.1f} {line[1]:+26.1f}")
        if eff["abstain"]["category"]:
            cols = []
            for k, o in enumerate(("abstain", "wrong")):
                a = [mean(v) for v in eff[o]["category"].values()]
                b = [mean(v) for v in eff[o]["silent"].values()]
                cols.append(fmt(boot_diff(a, b, seed=k)))
            say(f"  {'POOLED ' + name:38s} {cols[0]:>26s} {cols[1]:>26s}")


# ---------------------------------------------------------------- 3: the edit
def edit_table(groups, d, domain, say):
    say(f"\n=== 3. {domain}, counterfactual edit on named questions: category name minus sentence removed (points)")
    say(f"{'model':40s} {'n':>5s} {'declines':>26s} {'wrong answers':>26s}")
    seen = False
    for name, tags in groups:
        pooled = {o: defaultdict(list) for o in ("abstain", "wrong")}
        n_m = 0
        for t in tags:
            fam = read(os.path.join(d, f"abstain_{t}_edit_family.csv"), "passage")
            rem = read(os.path.join(d, f"abstain_{t}_edit_remove.csv"), "passage")
            if not fam or not rem:
                continue
            seen, n_m = True, n_m + 1
            f, r = {x["id"]: x for x in fam}, {x["id"]: x for x in rem}
            ids = sorted(set(f) & set(r))
            line = []
            for o in ("abstain", "wrong"):
                v = [100 * ((f[i]["outcome"] == o) - (r[i]["outcome"] == o)) for i in ids]
                line.append(mean(v))
                for i, x in zip(ids, v):
                    pooled[o][i].append(x)
            say(f"  {t:38s} {len(ids):5d} {line[0]:+26.1f} {line[1]:+26.1f}")
        if n_m:
            cols = []
            for k, o in enumerate(("abstain", "wrong")):
                a = [mean(v) for v in pooled[o].values()]
                cols.append(fmt(boot_diff(a, [0.0] * len(a), seed=10 + k)))
            say(f"  {'POOLED ' + name + f' ({n_m} models)':38s} {len(pooled['abstain']):5d} {cols[0]:>26s} {cols[1]:>26s}")
    if not seen:
        say("  no edit output yet")


# ---------------------------------------------------------------- 4: granularity
SHARES = (("abstained", ("abstained",)), ("category or broader", ("family-level", "broader")),
          ("specific and wrong", ("sibling", "other disease")), ("exact", ("exact",)))


def gran_table(grans, say):
    say("\n=== 4. PrimeKG, open-ended answers with the page: family-only minus silent pages (points)")
    say(f"{'model':40s} " + " ".join(f"{s:>24s}" for s, _ in SHARES))
    for name, path in grans:
        rows = read(path, "passage")
        if not rows:
            say(f"  {name}: no answers yet ({path})")
            continue
        tags = sorted({r["model"] for r in rows})
        pooled = {s: {"category": defaultdict(list), "silent": defaultdict(list)} for s, _ in SHARES}
        for t in tags:
            x = [r for r in rows if r["model"] == t]
            line = []
            for s, labs in SHARES:
                v = {}
                for band in ("category", "silent"):
                    y = [r for r in x if r["group"] == band]
                    v[band] = 100 * sum(r["label"] in labs for r in y) / max(1, len(y))
                    for r in y:
                        pooled[s][band][r["id"]].append(100 * (r["label"] in labs))
                line.append(v["category"] - v["silent"])
            say(f"  {t:38s} " + " ".join(f"{z:+24.1f}" for z in line))
        cols = []
        for k, (s, _) in enumerate(SHARES):
            a = [mean(v) for v in pooled[s]["category"].values()]
            b = [mean(v) for v in pooled[s]["silent"].values()]
            cols.append(fmt(boot_diff(a, b, seed=20 + k)))
        say(f"  {'POOLED ' + name + f' ({len(tags)} models)':38s} " + " ".join(f"{c:>24s}" for c in cols))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", action="append", default=[], help="NAME=TAG,TAG,...")
    ap.add_argument("--primekg", default="work")
    ap.add_argument("--globi", default="")
    ap.add_argument("--gran", action="append", default=[], help="NAME=granularity_answers csv")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    groups = [(g.split("=", 1)[0], [t for t in g.split("=", 1)[1].split(",") if t]) for g in a.group]
    grans = [tuple(g.split("=", 1)) for g in a.gran]
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    say("VAGUE-Page by group of models. Groups: " + "; ".join(f"{n} ({len(t)} models)" for n, t in groups))
    mc_tables(groups, a.primekg, "PrimeKG", say)
    edit_table(groups, a.primekg, "PrimeKG", say)
    if a.globi and os.path.isdir(a.globi):
        mc_tables(groups, a.globi, "GloBI", say)
        edit_table(groups, a.globi, "GloBI", say)
    gran_table(grans, say)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
