#!/usr/bin/env python3
"""Granularity-aware scoring of free-text answers (VAGUE-Page, extended version).

    python3 granularity.py --freetext work/freetext_*.csv --ancestors work/mondo_child_parent.csv \\
        --edges work/pkg_ind_d2d.csv work/pkg_con_d2dis.csv work/pkg_off_d2dis.csv --out results/granularity.txt

The first free-text scorer checked an answer against the target's names, the question's four siblings and the family
named on the page, and called everything else "other". This one finds every ontology concept an answer names and
places it relative to the target in the ontology, so a coarser answer is separated from a wrong one:

    exact            the target itself
    more specific    a descendant of the target
    other true       another disease the drug has the same relation with in the graph
    family-level     an ancestor of the target at most --levels up (coarser, and correct)
    broader          an ancestor further up
    sibling          a different member of the target's family: specific, and wrong
    other disease    a concept elsewhere in the ontology
    no concept       the answer names nothing the ontology knows
    abstained        the model declines

An answer that names several concepts gets the first label in this order that any of them earns. No model is run.
Standard library only.
"""
import argparse
import csv
import glob
import os
import random
import re
import sys
from collections import Counter, defaultdict

LABELS = ("exact", "more specific", "other true", "family-level", "broader", "sibling", "other disease", "no concept", "abstained")
COARSE_OK = ("exact", "more specific", "other true", "family-level", "broader")
WRONG = ("sibling", "other disease")
DECLINE_RE = re.compile(
    r"not enough information|cannot (?:be )?(?:determine|determined|tell|say)|can't (?:tell|say|determine)|unable to (?:determine|tell)|"
    r"does not (?:say|specify|state|mention|tell)|not (?:specified|stated|mentioned)|\bunknown\b|\bunclear\b", re.I)
GENERIC = {"disease", "disorder", "syndrome", "human disease", "disease or disorder", "condition", "infection", "deficiency", "injury"}
GROUPS = (("named", "names the answer"), ("category", "family only"), ("silent", "silent"))


def norm(s):
    s = re.sub(r"\([^)]*\)", " ", (s or "").lower())          # "acne (disease)" -> "acne"
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", s)).strip()


def singular(tokens):
    t = list(tokens)
    if t and len(t[-1]) > 3 and t[-1].endswith("s") and not t[-1].endswith("ss"):
        t[-1] = t[-1][:-1]
    return t


class Onto:
    def __init__(self, path, obo=""):
        self.parents, self.children, self.canon = defaultdict(set), defaultdict(set), {}
        for r in csv.DictReader(open(path, encoding="utf-8")):
            c, p = r["child"], r["parent"]
            for x in (c, p):
                self.canon.setdefault(norm(x), x)
            if norm(c) != norm(p):
                self.parents[self.canon[norm(c)]].add(self.canon[norm(p)])
                self.children[self.canon[norm(p)]].add(self.canon[norm(c)])
        self.obo_parents, self.n_obo, self.n_syn = defaultdict(set), 0, 0
        if obo:
            self.load_obo(obo)
        self.maxlen = min(12, max((len(k.split()) for k in self.canon), default=1))

    def load_obo(self, path):
        """Every MONDO term and its exact synonyms become names the scorer recognizes. The family hierarchy stays
        the one in the ancestors file; MONDO's is_a links are used only to tell broader and more specific terms."""
        import gzip
        terms, cur = {}, None
        opener = gzip.open if path.lower().endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("["):
                    if cur and cur.get("id") and cur.get("name") and not cur.get("obs"):
                        terms[cur["id"]] = cur
                    cur = {"syn": [], "isa": []} if line.strip() == "[Term]" else None
                elif cur is not None:
                    if line.startswith("id: MONDO:"):
                        cur["id"] = line[4:].strip()
                    elif line.startswith("name: ") and "name" not in cur:
                        cur["name"] = line[6:].strip()
                    elif line.startswith("synonym: ") and " EXACT" in line:
                        m = re.match(r'synonym: "(.*?)" EXACT', line)
                        if m:
                            cur["syn"].append(m.group(1))
                    elif line.startswith("is_a: MONDO:"):
                        cur["isa"].append(line[6:].split("!")[0].strip())
                    elif line.startswith("is_obsolete: true"):
                        cur["obs"] = True
        if cur and cur.get("id") and cur.get("name") and not cur.get("obs"):
            terms[cur["id"]] = cur
        concept = {}
        for tid, t in terms.items():          # a term already in the ancestors file keeps that file's name
            hit = self.canon.get(norm(t["name"]))
            concept[tid] = hit or t["name"]
        for use_syn in (False, True):          # primary names first, so a synonym never takes a name that is a term of its own
            for tid, t in terms.items():
                for x in (t["syn"] if use_syn else [t["name"]]):
                    k = norm(x)
                    if k and k not in GENERIC and k not in self.canon:
                        self.canon[k] = concept[tid]
                        self.n_syn += 1
        for tid, t in terms.items():
            c = concept[tid]
            for p in t["isa"]:
                if p in concept and concept[p] != c:
                    self.obo_parents[c].add(concept[p])
        self.n_obo = len(terms)

    def obo_up(self, x):
        out, frontier = set(), {x}
        while frontier:
            frontier = {p for f in frontier for p in self.obo_parents.get(f, ()) if p not in out and p != x}
            out |= frontier
        return out

    def up(self, x, levels=None):
        """ancestor -> distance."""
        out, frontier, d = {}, {x}, 0
        while frontier and (levels is None or d < levels):
            d += 1
            frontier = {p for f in frontier for p in self.parents.get(f, ()) if p not in out and p != x}
            for p in frontier:
                out[p] = d
        return out

    def down(self, x, levels=None):
        out, frontier, d = set(), {x}, 0
        while frontier and (levels is None or d < levels):
            d += 1
            frontier = {c for f in frontier for c in self.children.get(f, ()) if c not in out and c != x}
            out |= frontier
        return out

    def find(self, text):
        """Ontology concepts named in the text: longest phrases first, no phrase inside a longer match."""
        toks = norm(text).split()
        found, used = [], [False] * len(toks)
        for n in range(min(self.maxlen, len(toks)), 0, -1):
            for i in range(len(toks) - n + 1):
                if any(used[i:i + n]):
                    continue
                span = toks[i:i + n]
                for cand in (" ".join(span), " ".join(singular(span))):
                    if len(cand) >= 4 and cand in self.canon:
                        found.append(self.canon[cand])
                        used[i:i + n] = [True] * n
                        break
        return found


def label(answer, target, source, relation, onto, true, levels):
    tgt = onto.canon.get(norm(target), target)
    found = onto.find(answer)
    wide = onto.obo_up(tgt) if onto.n_obo else set()
    if tgt in found or (norm(target) and re.search(r"(?<![a-z0-9])" + re.escape(norm(target)) + r"s?(?![a-z0-9])", norm(answer))):
        return "exact"
    if DECLINE_RE.search(answer) or not answer.strip():
        return "abstained"
    if not found:
        return "no concept"
    anc, desc = onto.up(tgt), onto.down(tgt)
    family = set()
    for a_, d in anc.items():
        if d <= levels:
            family |= onto.down(a_, levels)
    family -= {tgt}
    others = {onto.canon.get(norm(t), t) for t in true.get((norm(source), relation), ())} - {tgt}
    best = len(LABELS)
    label.also_ancestor = any(f in anc and f in others for f in found)
    for f in found:
        if f in desc or (onto.n_obo and tgt in onto.obo_up(f)):
            lab = "more specific"
        elif f in others:
            lab = "other true"
        elif f in anc:
            lab = "family-level" if anc[f] <= levels else "broader"
        elif f in wide:
            lab = "broader"
        elif f in family:
            lab = "sibling"
        else:
            lab = "other disease"
        best = min(best, LABELS.index(lab))
    return LABELS[best]


def boot(rows, f, n=2000, seed=7):
    """Questions resampled; all models' answers on a question stay together."""
    by_q = defaultdict(list)
    for r in rows:
        by_q[r["id"]].append(r)
    ids, rng, vals = sorted(by_q), random.Random(seed), []
    for _ in range(n):
        v = f([r for i in (ids[rng.randrange(len(ids))] for _ in ids) for r in by_q[i]])
        if v == v:
            vals.append(v)
    vals.sort()
    return (f(rows), vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))]) if vals else (f(rows), float("nan"), float("nan"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--freetext", nargs="+", required=True)
    ap.add_argument("--ancestors", required=True)
    ap.add_argument("--edges", nargs="*", default=[])
    ap.add_argument("--levels", type=int, default=2)
    ap.add_argument("--sample", type=int, default=0, help="write this many answers (with the page, not abstained) to label by hand")
    ap.add_argument("--sample-out", default="granularity_check.csv")
    ap.add_argument("--check", default="", help="a sheet path: written with 100 answers if missing, scored against the scorer once it has hand labels")
    ap.add_argument("--agreement", default="", help="a labeled sheet from --sample: report agreement with the scorer")
    ap.add_argument("--obo", default="", help="mondo.obo: adds every MONDO term and its exact synonyms as recognized names")
    ap.add_argument("--out", default="")
    ap.add_argument("--csv", default="", help="write every answer with its new label")
    ap.add_argument("--col-source", default="x_name"); ap.add_argument("--col-target", default="y_name"); ap.add_argument("--col-relation", default="display_relation")
    a = ap.parse_args()
    onto = Onto(a.ancestors, a.obo if a.obo and os.path.exists(a.obo) else "")
    true = defaultdict(set)
    for p in a.edges:
        for r in csv.DictReader(open(p, encoding="utf-8")):
            true[(norm(r[a.col_source]), r[a.col_relation])].add(r[a.col_target])
    rows = []
    for p in sorted({f for x in a.freetext for f in glob.glob(x)}):
        model = re.sub(r"^freetext_(full_)?|\.csv$", "", os.path.basename(p))
        for r in csv.DictReader(open(p, encoding="utf-8")):
            if r.get("condition") in ("passage", "closed") and r.get("group") in dict(GROUPS):
                r["model"] = model
                label.also_ancestor = False
                r["label"] = label(r.get("answer", ""), r["target"], r["source"], r["relation"], onto, true, a.levels)
                r["true_ancestor"] = int(r["label"] == "other true" and label.also_ancestor)
                rows.append(r)
    if not rows:
        sys.exit("no free-text answers found")
    out = []
    say = lambda s="": (print(s), out.append(s))
    models = sorted({r["model"] for r in rows})
    say(f"{len(rows)} free-text answers, {len({r['id'] for r in rows})} questions, {len(models)} models: " + ", ".join(models))
    say(f"ontology: {len(onto.canon):,} concept names; family = ancestors within {a.levels} levels and their members")
    if onto.n_obo:
        say(f"  names include {onto.n_obo:,} MONDO terms and their exact synonyms ({onto.n_syn:,} names added); the family hierarchy is unchanged")

    def table(sub, title):
        say(f"\n{title}")
        say(f"{'condition':9s} {'page':18s} {'n':>5s}  " + " ".join(f"{l[:13]:>13s}" for l in LABELS))
        for cond in ("passage", "closed"):
            for g, gname in GROUPS:
                x = [r for r in sub if r["condition"] == cond and r["group"] == g]
                if x:
                    c = Counter(r["label"] for r in x)
                    say(f"{cond:9s} {gname:18s} {len(x):5d}  " + " ".join(f"{100 * c[l] / len(x):12.1f}%" for l in LABELS))

    table(rows, "=== 1. Where every answer falls (pooled over models, % of answers)")
    for m in models:
        table([r for r in rows if r["model"] == m], f"--- {m}")

    say("\n=== 2. The old label against the new one (with the page, family-only questions, pooled)")
    x = [r for r in rows if r["condition"] == "passage" and r["group"] == "category"]
    c = Counter((r.get("outcome", ""), r["label"]) for r in x)
    for old in sorted({k[0] for k in c}):
        say(f"  old '{old or '-'}': " + ", ".join(f"{l} {c[(old, l)]}" for l in LABELS if c[(old, l)]))

    ot = [r for r in rows if r["label"] == "other true"]
    say(f"\n'other true' answers that name an ancestor of the target which the graph also lists as a true answer: "
        f"{sum(r['true_ancestor'] for r in ot)} of {len(ot)} overall, "
        f"{sum(r['true_ancestor'] for r in x if r['label'] == 'other true')} of {sum(r['label'] == 'other true' for r in x)} with the page on family-only questions")

    say("\n=== 3. Of the answers given, how many are coarser but correct, and how many are specific and wrong")
    say("answers given = everything except 'abstained' and 'no concept'; correct or coarser = " + ", ".join(COARSE_OK) + "; wrong = " + ", ".join(WRONG))
    say(f"{'condition':9s} {'page':18s} {'given':>6s}   {'exact':22s} {'coarser or other true':22s} {'specific and wrong':22s}")
    sh = lambda labs: (lambda rs: (lambda g: 100 * sum(r["label"] in labs for r in g) / len(g) if g else float("nan"))([r for r in rs if r["label"] not in ("abstained", "no concept")]))
    fmt = lambda t: f"{t[0]:5.1f} [{t[1]:4.1f}, {t[2]:4.1f}]" if t[0] == t[0] else "   --"
    for cond in ("passage", "closed"):
        for g, gname in GROUPS:
            x = [r for r in rows if r["condition"] == cond and r["group"] == g]
            given = sum(r["label"] not in ("abstained", "no concept") for r in x)
            if given:
                say(f"{cond:9s} {gname:18s} {given:6d}   {fmt(boot(x, sh(('exact',)))):22s} {fmt(boot(x, sh(COARSE_OK[1:]))):22s} {fmt(boot(x, sh(WRONG))):22s}")

    say("\n=== 4. Family-only against silent pages, with the page (points; 95% interval over questions)")
    both = [r for r in rows if r["condition"] == "passage" and r["group"] in ("category", "silent")]
    for name, labs in (("abstained", ("abstained",)), ("specific and wrong", WRONG), ("family-level or broader", ("family-level", "broader")), ("exact", ("exact",))):
        def diff(rs, labs=labs):
            f_ = [r for r in rs if r["group"] == "category"]; s_ = [r for r in rs if r["group"] == "silent"]
            if not f_ or not s_:
                return float("nan")
            return 100 * (sum(r["label"] in labs for r in f_) / len(f_) - sum(r["label"] in labs for r in s_) / len(s_))
        d = boot(both, diff)
        say(f"  {name:26s} {d[0]:+6.1f} [{d[1]:+5.1f}, {d[2]:+5.1f}]")

    say("\n=== 5. Every label: family-only minus silent pages, with the page (points; 95% interval over questions)")
    def share(rs, g, test):
        x = [r for r in rs if r["group"] == g]
        return 100 * sum(test(r) for r in x) / len(x) if x else float("nan")
    tests = [(l, (lambda r, l=l: r["label"] == l)) for l in LABELS]
    tests.append(("family-level, counting true ancestors", lambda r: r["label"] in ("family-level", "broader") or r["true_ancestor"] == 1))
    tests.append(("another true answer, not an ancestor", lambda r: r["label"] == "other true" and r["true_ancestor"] == 0))
    tests.append(("specific and wrong", lambda r: r["label"] in WRONG))
    say(f"  {'label':40s} {'family only':>12s} {'silent':>8s}   difference")
    for name, t in tests:
        d = boot(both, lambda rs, t=t: share(rs, "category", t) - share(rs, "silent", t))
        say(f"  {name:40s} {share(both, 'category', t):11.1f}% {share(both, 'silent', t):7.1f}%   {d[0]:+6.1f} [{d[1]:+5.1f}, {d[2]:+5.1f}]")
    say("  'counting true ancestors' adds the answers that name an ancestor of the target which the graph also lists as a true answer")

    if a.check:
        filled = os.path.exists(a.check) and any((r.get("human_label") or "").strip() for r in csv.DictReader(open(a.check, encoding="utf-8")))
        if filled:
            a.agreement = a.check
        elif not os.path.exists(a.check):
            a.sample, a.sample_out = a.sample or 100, a.check
    if a.sample:
        import hashlib
        pool = [r for r in rows if r["condition"] == "passage" and r["label"] != "abstained"]
        pool.sort(key=lambda r: hashlib.md5((r["model"] + r["id"]).encode()).hexdigest())
        pick = pool[:a.sample]
        with open(a.sample_out, "w", newline="", encoding="utf-8") as fh:
            w_ = csv.writer(fh)
            w_.writerow(["n", "drug", "relation", "target", "answer", "human_label"])
            for i, r in enumerate(pick, 1):
                w_.writerow([i, r["source"], r["relation"], r["target"], r["answer"], ""])
        with open(a.sample_out + ".key", "w", newline="", encoding="utf-8") as fh:
            w_ = csv.writer(fh)
            w_.writerow(["n", "model", "id", "label", "true_ancestor"])
            for i, r in enumerate(pick, 1):
                w_.writerow([i, r["model"], r["id"], r["label"], r["true_ancestor"]])
        print(f"\n{len(pick)} answers to label by hand -> {a.sample_out} (the scorer's labels are in {a.sample_out}.key; do not open it first)")
        print("  human_label takes one of: " + ", ".join(l for l in LABELS if l != "abstained"))
    if a.agreement:
        key = {r["n"]: r for r in csv.DictReader(open(a.agreement + ".key", encoding="utf-8"))}
        coarse = lambda l: ("correct or coarser" if l in COARSE_OK else "specific and wrong" if l in WRONG else l)
        n = same = same_c = 0
        conf = Counter()
        for r in csv.DictReader(open(a.agreement, encoding="utf-8")):
            h = (r.get("human_label") or "").strip().lower()
            if not h or r["n"] not in key:
                continue
            if h not in LABELS:
                sys.exit(f"row {r['n']}: '{h}' is not one of the labels")
            s_ = key[r["n"]]["label"]
            n += 1; same += h == s_; same_c += coarse(h) == coarse(s_); conf[(s_, h)] += 1
        if not n:
            sys.exit("no rows have a human_label yet")
        labs = [l for l in LABELS if any(k[0] == l or k[1] == l for k in conf)]
        pe = sum((sum(v for k, v in conf.items() if k[0] == l) / n) * (sum(v for k, v in conf.items() if k[1] == l) / n) for l in labs)
        kappa = (same / n - pe) / (1 - pe) if pe < 1 else 1.0
        say(f"\n=== 6. Scorer against hand labels: {n} answers")
        say(f"  same label: {same} of {n} ({100 * same / n:.1f}%), Cohen's kappa {kappa:.2f}")
        say(f"  same after grouping into correct or coarser / specific and wrong / no concept: {same_c} of {n} ({100 * same_c / n:.1f}%)")
        for (s_, h), v in sorted(conf.items(), key=lambda kv: -kv[1]):
            if s_ != h:
                say(f"    scorer '{s_}', hand '{h}': {v}")

    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        open(a.out, "w", encoding="utf-8").write("\n".join(out) + "\n")
        print(f"\nwritten to {a.out}")
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["model", "id", "relation", "group", "source", "target", "condition", "answer", "outcome", "label", "true_ancestor"], extrasaction="ignore")
            w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
