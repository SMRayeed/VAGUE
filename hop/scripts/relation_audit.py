#!/usr/bin/env python3
"""Does the passage state the asked relation, or only name the entity?

The first audit found that on entity-level items the passages always name the bridge and the answer, but often do
not state the relation the question asks about (a reversed predator and prey relation, an adverse effect in place of
a contraindication, a nomination in place of an award). This script measures that on more items and asks whether
model precision depends on it.

    python3 relation_audit.py make     --items 'eval4/items_*.jsonl' --labels-key eval4/audit/audit_labels_key.csv \\
                                       --out eval4/audit/relation --n 100
        audit_relation.csv: --n main items whose two passages are both entity-level (spread evenly over domains,
        leaving out items of the first audit), with the two relations written out and an empty column per hop.
        audit_relation_key.csv: which item each row is. With --batch 2: a second sheet of new items
        (audit_relation_b2.csv, ids continue), --quota to take more from some domains, and --second 0.2 to write a
        fifth of its rows to a sheet for a second annotator.
    python3 relation_audit.py classify --items ... --out eval4/audit/relation --model gpt-6.2-sol --audited-only
        The same judgment by a model, with the annotators' rules, on the audited items (--audited-only) or on every
        entity-level item; labels go to relation_model_<model>.jsonl. `score` compares each labeler with the sheets.
    python3 relation_audit.py score    --dir eval4/audit/relation --items ... --filled filled/*.csv
        Agreement on rows labeled twice; each model labeler against the sheets; how often each hop's relation is
        stated, by domain and weighted to all entity-level items.
    python3 relation_audit.py split    --items ... --dir eval4/audit/relation --filled filled/*.csv \\
                                       --answers eval4/answers [--api-answers ...] [--labeler <name> ...]
        Multiple-choice precision (both passages) on entity-level items, by whether both relations are stated: for
        each model and pooled, with 95% intervals, with and without the prior-knowledge control, by domain, and by
        what the passages do instead; category-level precision for reference. Uses the sheets, and each labeler named.
    python3 relation_audit.py quick    --items ... --labels-key eval4/audit/audit_labels_key.csv --resolve <filled
                                       resolve sheets> --answers eval4/answers
        A first look with no new labels: the entity-level items of the first audit, split by whether the annotators
        could pick the answer from the passages alone.

Labels per hop: stated (the passage states this relation between these two entities, in this direction), reversed
(the same relation the other way round), other (a different relation between them), mention (it names the entity but
states no relation between them).
"""
import argparse
import concurrent.futures as cf
import csv
import glob
import json
import os
import random
import re
import sys
import threading
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

LABELS = ("stated", "reversed", "other", "mention")
PHRASE = {
    "indication": "{x} is used to treat {y}", "contraindication": "{x} must not be given in {y}",
    "phenotype present": "{x} has the recorded feature {y}", "treated with": "{x} is treated with {y}",
    "treats": "{x} treats {y}", "palliates": "{x} relieves the symptoms of {y}", "presents": "{x} presents with {y}",
    "localizes": "{x} affects {y}", "eats": "{x} feeds on {y}", "feedsOn": "{x} feeds on {y}",
    "preysOn": "{x} preys on {y}", "parasiteOf": "{x} is a parasite of {y}", "pollinates": "{x} pollinates {y}",
    "targets": "{x} acts on {y}", "in pathway": "{x} is part of the pathway {y}",
    "in process": "{x} takes part in {y}", "uses software": "{x} uses {y}", "uses technique": "{x} uses {y}",
}


def phrase(rel, x, y):
    return PHRASE.get(rel, "for {x}, the " + rel + " is {y}").format(x=x, y=y)


def pair_of(it):
    """The two relation names of an item. Items store them as one string, "r1 -> r2"; in Wikidata each side is
    "chain id|relation name"."""
    p = it.get("pair") or ""
    parts = [x.strip() for x in p.split(" -> ")] if isinstance(p, str) else list(p)
    parts = [x.split("|")[-1].strip() for x in parts]
    return (parts + ["?", "?"])[:2] if len(parts) >= 2 else ["?", "?"]


def read_items(patterns):
    items = {}
    for p in sorted({f for x in patterns for f in glob.glob(x)}):
        for l in open(p, encoding="utf-8"):
            if l.strip():
                it = json.loads(l)
                items[it["id"]] = it
    if not items:
        sys.exit(f"no items match {patterns}")
    return items


def entity_level(it):
    return it.get("kind") != "hop1" and it["state_1"] == "named" and it["state_2"] == "named"


def relations(it):
    r1, r2 = pair_of(it)
    return phrase(r1, it["a"], it["b"]), phrase(r2, it["b"], it["c"])


def norm(v):
    v = (v or "").strip().lower()
    for lab in LABELS:
        if v.startswith(lab[:4]):
            return lab
    return ""


def kappa(x, y):
    n = len(x)
    if not n:
        return float("nan"), float("nan"), 0
    po = sum(a == b for a, b in zip(x, y)) / n
    cx, cy = Counter(x), Counter(y)
    pe = sum(cx[k] * cy[k] for k in set(cx) | set(cy)) / n / n
    return 100 * po, (po - pe) / (1 - pe) if pe < 1 else 1.0, n


# ------------------------------------------------------------------------------------------------ make
def read_keys(d):
    """audit_id -> {item, graph, batch}, from every key file of the relation audit (one per batch)."""
    key = {}
    for p in sorted(glob.glob(os.path.join(d, "audit_relation_key*.csv"))):
        for r in csv.DictReader(open(p, encoding="utf-8")):
            key[r["audit_id"]] = r
    return key


def make(a):
    items = read_items(a.items)
    done = set()
    if a.labels_key and os.path.exists(a.labels_key):
        done = {r["item"] for r in csv.DictReader(open(a.labels_key, encoding="utf-8"))}
    os.makedirs(a.out, exist_ok=True)
    old = read_keys(a.out)
    if old and a.batch == 1:
        sys.exit(f"{a.out} already holds a relation sheet ({len(old)} rows). For more items: --batch 2")
    done |= {r["item"] for r in old.values()}
    rng = random.Random(a.seed + a.batch)
    by = defaultdict(list)
    for it in items.values():
        if entity_level(it) and it["id"] not in done:
            by[it["graph"]].append(it)
    for g in by.values():
        g.sort(key=lambda it: it["id"])
        rng.shuffle(g)
    pick = []
    quota = dict((k, int(v)) for k, v in (x.split("=") for x in a.quota.split(",") if x)) if a.quota else {}
    for g in sorted(quota):                                      # first the domains with a quota
        while quota[g] > 0 and by.get(g) and len(pick) < a.n:
            pick.append(by[g].pop())
            quota[g] -= 1
    while len(pick) < a.n and any(by.values()):                  # then every domain in turn
        for g in sorted(by):
            if by[g] and len(pick) < a.n:
                pick.append(by[g].pop())
    rng.shuffle(pick)
    start = max([int(k[1:]) for k in old] or [0])
    sfx = "" if a.batch == 1 else f"_b{a.batch}"
    rows, key = [], []
    for k, it in enumerate(pick, start + 1):
        rel1, rel2 = relations(it)
        aid = f"R{k:03d}"
        rows.append({"audit_id": aid, "question": it["question"], "source_A": it["a"], "bridge_B": it["b"], "answer_C": it["c"],
                     "relation_1": rel1, "passage_1": it["passage_1"], "relation_2": rel2, "passage_2": it["passage_2"],
                     "hop1_relation": "", "hop2_relation": "", "note": ""})
        key.append({"audit_id": aid, "item": it["id"], "graph": it["graph"]})

    def write(name, rs):
        with open(os.path.join(a.out, name), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, list(rs[0]))
            w.writeheader()
            w.writerows(rs)
    write(f"audit_relation{sfx}.csv", rows)
    write(f"audit_relation_key{sfx}.csv", key)
    print(f"wrote {len(rows)} items to {a.out}/audit_relation{sfx}.csv "
          f"({', '.join(f'{g} {n}' for g, n in sorted(Counter(r['graph'] for r in key).items()))}); "
          f"{sum(len(v) for v in by.values()):,} entity-level items not sampled")
    if a.second:
        graph = {r["audit_id"]: r["graph"] for r in key}
        sub, n2 = [], max(1, round(a.second * len(rows)))
        pool = defaultdict(list)
        for r in rows:
            pool[graph[r["audit_id"]]].append(r)
        while len(sub) < n2 and any(pool.values()):
            for g in sorted(pool):
                if pool[g] and len(sub) < n2:
                    sub.append(pool[g].pop())
        sub.sort(key=lambda r: r["audit_id"])
        write(f"audit_relation{sfx}_second.csv", sub)
        print(f"wrote {len(sub)} of them to {a.out}/audit_relation{sfx}_second.csv for a second annotator")


def fix(a):
    """v33: the relation sentences of earlier sheets were cut to one letter ("X [c] Y"). Writes every sheet again
    from its key, same rows and ids, with the relations spelled out, and sets aside the model labels made with the
    cut sentences."""
    items = read_items(a.items)
    n = 0
    for kp in sorted(glob.glob(os.path.join(a.out, "audit_relation_key*.csv"))):
        sfx = os.path.basename(kp)[len("audit_relation_key"):-len(".csv")]
        key = list(csv.DictReader(open(kp, encoding="utf-8")))
        rows = {}
        for k in key:
            it = items[k["item"]]
            rel1, rel2 = relations(it)
            rows[k["audit_id"]] = {"audit_id": k["audit_id"], "question": it["question"], "source_A": it["a"], "bridge_B": it["b"],
                                   "answer_C": it["c"], "relation_1": rel1, "passage_1": it["passage_1"], "relation_2": rel2,
                                   "passage_2": it["passage_2"], "hop1_relation": "", "hop2_relation": "", "note": ""}
        for name, ids in [(f"audit_relation{sfx}.csv", list(rows))] + [
                (os.path.basename(p), [r["audit_id"] for r in csv.DictReader(open(p, encoding="utf-8"))])
                for p in glob.glob(os.path.join(a.out, f"audit_relation{sfx}_second.csv"))]:
            with open(os.path.join(a.out, name), "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, list(next(iter(rows.values()))))
                w.writeheader()
                w.writerows(rows[i] for i in ids)
            print(f"wrote {name} again ({len(ids)} rows), for example: {rows[ids[0]]['relation_1']} / {rows[ids[0]]['relation_2']}")
            n += 1
    old = glob.glob(os.path.join(a.out, "relation_model*.jsonl"))
    if old:
        os.makedirs(os.path.join(a.out, "before_fix"), exist_ok=True)
        for p in old:
            os.replace(p, os.path.join(a.out, "before_fix", os.path.basename(p)))
        print(f"moved {len(old)} model label file(s) to {a.out}/before_fix (made with the cut relation sentences)")
    by = Counter()
    for it in items.values():
        if entity_level(it):
            by[(it["graph"],) + tuple(pair_of(it))] += 1
    print("relation sentences by chain type (entity-level items):")
    seen = set()
    for it in items.values():
        k = (it["graph"],) + tuple(pair_of(it))
        if entity_level(it) and k not in seen:
            seen.add(k)
            print(f"  {it['graph']:<10}{by[k]:>5}  {' / '.join(relations(dict(it, a='A', b='B', c='C')))}")


# ------------------------------------------------------------------------------------------------ classify
PROMPT = """You check whether a passage states a given relation between two named entities. Judge only from the
passage: do not use what you know, and do not judge whether the relation is true.

Relation to check: {rel}
Passage (from the page of the first entity, which may be called "it", "the drug", "the species"):
\"\"\"{passage}\"\"\"

Labels:
stated    the passage states this relation between these two entities, in this direction. Other wording counts
          ("is indicated for" = "is used to treat"; "diet consists of" = "feeds on"). Passive voice counts when the
          roles are the same ("C is eaten by B" states that B feeds on C). A relation that held in the past counts.
          Hedged statements count ("may be used for", "occasionally eats"). A relation that spans two sentences
          with a clear reference counts.
reversed  the passage states the same relation with the two entities' roles swapped (the second entity feeds on
          the first; the second entity is listed as a predator of the first).
other     the passage links the two entities by a different relation, or denies the relation: a side effect where
          the relation is "must not be given in"; "is being studied for" where it is "is used to treat"; a
          nomination where it is receiving an award; a condition to be told apart from, or a complication of
          treatment, where it is a recorded feature; sharing a habitat where it is feeding.
mention   the passage names the second entity without linking it to the first (a list of related topics, a
          heading, a sentence about something else), or does not name it. Also mention when the relation is stated
          only about a broader group, or when the passage uses a different name that nothing in the passage ties
          to the name given here.
When two labels fit, the strongest wins: stated, then reversed, then other, then mention.

Answer with one word (stated, reversed, other or mention):"""


def tag_of(model):
    return re.sub(r"[^A-Za-z0-9._-]", "_", model)


def classify(a):
    import api_run as A
    items = read_items(a.items)
    todo = [it for it in items.values() if entity_level(it)]
    os.makedirs(a.out, exist_ok=True)
    if a.audited_only:
        aud = {r["item"] for r in read_keys(a.out).values()}
        todo = [it for it in todo if it["id"] in aud]
    path = os.path.join(a.out, f"relation_model_{tag_of(a.model)}.jsonl")
    done = set()
    if os.path.exists(path):
        for l in open(path, encoding="utf-8"):
            try:
                done.add(json.loads(l)["item"])
            except ValueError:
                pass
    todo = [it for it in todo if it["id"] not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(todo)} entity-level items to classify ({len(done)} already done) with {a.model}")
    if not todo:
        return
    A.need_key(a, [a.model])
    pin, pout = A.PRICE.get(a.model, (0, 0))
    spent, lock, stop = [0.0], threading.Lock(), threading.Event()

    def ask(text):
        b = A.body(a.model, text, a.effort)
        b["max_tokens" if A.claude(a.model) else "max_output_tokens"] = 4000
        resp = A.api(a, "POST", "/messages" if A.claude(a.model) else "/responses", json.dumps(b).encode(), anthropic=A.claude(a.model))
        p = A.parse(resp)
        with lock:
            spent[0] += (p["in"] * pin + p["out"] * pout) / 1e6
            if a.max_cost and spent[0] > a.max_cost:
                stop.set()
        m = re.findall(r"\b(stated|reversed|other|mention)\b", p["text"].lower())
        return m[-1] if m else "", p["text"][-80:]

    def run(it):
        if stop.is_set():
            return None
        rel1, rel2 = relations(it)
        h1, t1 = ask(PROMPT.format(rel=rel1, passage=it["passage_1"]))
        h2, t2 = ask(PROMPT.format(rel=rel2, passage=it["passage_2"]))
        return {"item": it["id"], "graph": it["graph"], "hop1_relation": h1, "hop2_relation": h2, "model": a.model,
                "raw1": t1, "raw2": t2}

    n = 0
    with open(path, "a", encoding="utf-8") as fh, cf.ThreadPoolExecutor(a.threads) as ex:
        for fut in cf.as_completed([ex.submit(run, it) for it in todo]):
            try:
                r = fut.result()
            except Exception as e:                                      # noqa: BLE001
                print(f"  error: {str(e)[:160]}", file=sys.stderr)
                continue
            if r:
                fh.write(json.dumps(r) + "\n")
                fh.flush()
                n += 1
                if n % 50 == 0:
                    print(f"  {n}/{len(todo)}, ${spent[0]:.2f}", flush=True)
    print(f"{n} items classified; cost at standard prices ${spent[0]:.2f}"
          + (f"; stopped at the cap of ${a.max_cost:.2f}, run again to continue" if stop.is_set() else ""))


# ------------------------------------------------------------------------------------------------ score
def read_filled(p):
    return {r["audit_id"]: r for r in csv.DictReader(open(p, encoding="utf-8-sig"))}


def human_labels(d, filled):
    """item -> {hop1_relation, hop2_relation, graph, n}: the sheets' label for each audited row. A row labeled in one
    sheet keeps that label; a row labeled in several keeps it only where they all agree on both passages."""
    key = read_keys(d)
    sheets = [read_filled(p) for p in sorted(filled)]
    out = {}
    for aid, k in key.items():
        lab, n = {}, 0
        for h in ("hop1_relation", "hop2_relation"):
            vals = [norm(s[aid].get(h)) for s in sheets if aid in s]
            vals = [v for v in vals if v]
            n = max(n, len(vals))
            if vals and all(v == vals[0] for v in vals):
                lab[h] = vals[0]
        if len(lab) == 2:
            out[k["item"]] = dict(lab, graph=k["graph"], n=n)
    return out, key, sheets


def model_labels(d):
    """labeler -> item -> labels, from every relation_model*.jsonl (relation_model.jsonl is Haiku with the first,
    short prompt; relation_model_<model>.jsonl uses the annotators' rules)."""
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "relation_model*.jsonl"))):
        name = os.path.basename(p)[len("relation_model"):-len(".jsonl")].lstrip("_") or "claude-haiku-5-5, first prompt"
        lab = {}
        for l in open(p, encoding="utf-8"):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            if r.get("hop1_relation") and r.get("hop2_relation"):
                lab[r["item"]] = r
        if lab:
            out[name] = lab
    return out


def both(v):
    return v["hop1_relation"] == "stated" and v["hop2_relation"] == "stated"


def score(a):
    hum, key, sheets = human_labels(a.dir, a.filled)
    mods = model_labels(a.dir)
    two = sum(1 for v in hum.values() if v["n"] >= 2)
    print(f"{len(key)} audited items; {len(hum)} usable ({two} labeled in two sheets and agreed, "
          f"{len(hum) - two} labeled in one sheet)\n")
    for h in ("hop1_relation", "hop2_relation"):
        pairs = []
        for aid in key:
            vals = [norm(s[aid].get(h)) for s in sheets if aid in s]
            vals = [v for v in vals if v]
            if len(vals) >= 2:
                pairs.append((vals[0], vals[1]))
        if pairs:
            ag, k, n = kappa(*zip(*pairs))
            print(f"rows labeled twice, {h}: {n} items, agreement {ag:.1f}%, kappa {k:.2f}")
    if mods:
        print(f"\n{'labeler against the sheets':<40}{'items':>6}{'hop 1: agree':>14}{'kappa':>7}{'hop 2: agree':>14}{'kappa':>7}"
              f"{'both stated: agree':>20}{'kappa':>7}")
    for name, mod in mods.items():
        ids = [i for i in hum if i in mod]
        if not ids:
            continue
        cells = []
        for h in ("hop1_relation", "hop2_relation"):
            ag, k, _ = kappa([hum[i][h] == "stated" for i in ids], [mod[i][h] == "stated" for i in ids])
            cells += [ag, k]
        ag, k, _ = kappa([both(hum[i]) for i in ids], [both(mod[i]) for i in ids])
        print(f"{name:<40}{len(ids):>6}{cells[0]:>13.1f}%{cells[1]:>7.2f}{cells[2]:>13.1f}%{cells[3]:>7.2f}{ag:>19.1f}%{k:>7.2f}")
    if mods:
        print("(agreement on stated or not, per passage, and on both passages stated, which is what the split uses; "
              "a labeler is worth using on all items from a kappa of about 0.7)")
    pop = Counter()
    if a.items:
        pop = Counter(it["graph"] for it in read_items(a.items).values() if entity_level(it))
    for name, lab in [("sheets", hum)] + [(f"labeler {n}", m) for n, m in mods.items()]:
        if not lab:
            continue
        print(f"\nlabels by the {name}, share of items (%)")
        print(f"{'domain':<12}{'hop':<6}{'n':>6}" + "".join(f"{x:>10}" for x in LABELS) + f"{'both stated':>13}")
        share = {}
        for g in sorted({v["graph"] for v in lab.values()}) + ["all"]:
            sub = [v for v in lab.values() if g == "all" or v["graph"] == g]
            share[g] = sum(both(v) for v in sub) / len(sub)
            for h, hn in (("hop1_relation", "1"), ("hop2_relation", "2")):
                c = Counter(v[h] for v in sub)
                print(f"{g:<12}{hn:<6}{len(sub):>6}" + "".join(f"{100 * c[x] / len(sub):>10.1f}" for x in LABELS)
                      + (f"{100 * share[g]:>13.1f}" if hn == "1" else ""))
        if pop and all(g in share for g in pop):
            w = sum(pop[g] * share[g] for g in pop) / sum(pop.values())
            print(f"both stated, domains weighted by their number of entity-level items "
                  f"({', '.join(f'{g} {n}' for g, n in sorted(pop.items()))}): {100 * w:.1f}%")


# ------------------------------------------------------------------------------------------------ split
def outcome(it, pick):
    return "correct" if pick == it["answer"] else ("declined" if pick == it["nei"] else "wrong")


def prec(o):
    a = [x for x in o if x != "declined"]
    return sum(x == "correct" for x in a) / len(a) if a else float("nan")


def answered(o):
    return sum(x != "declined" for x in o) / len(o) if o else float("nan")


def flat(gs):
    return [x for g in gs for x in g]


def boot_diff(ga, gb, n=2000, seed=0):
    """ga, gb: item -> outcomes (one per model). Precision of ga minus gb; items resampled within each group."""
    rng = random.Random(seed)
    A_, B_ = [g for g in ga.values() if g], [g for g in gb.values() if g]
    if not A_ or not B_:
        return float("nan"), float("nan"), float("nan")
    d = []
    for _ in range(n):
        x = prec(flat(A_[rng.randrange(len(A_))] for _ in A_))
        y = prec(flat(B_[rng.randrange(len(B_))] for _ in B_))
        if x == x and y == y:
            d.append(x - y)
    d.sort()
    if not d:
        return float("nan"), float("nan"), float("nan")
    return prec(flat(A_)) - prec(flat(B_)), d[int(.025 * len(d))], d[int(.975 * len(d)) - 1]


def pc(x, w=9):
    return f"{'--':>{w}}" if x != x else f"{100 * x:>{w}.1f}"


def iv(t, w=20):
    v, lo, hi = t
    return f"{'--':>8}{'':>{w}}" if v != v else f"{100 * v:>+8.1f}{f'{100 * lo:+.1f} to {100 * hi:+.1f}':>{w}}"


PRIMARY = set()          # models of the first answers folder (the open models): the pooled rows use these only


def read_answers(dirs, items):
    """model -> cond -> item -> pick, for the conditions the split needs (both passages; no passage)."""
    ans = defaultdict(lambda: defaultdict(dict))
    PRIMARY.clear()
    for k, d in enumerate(dirs):
        for p in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
            for l in open(p, encoding="utf-8"):
                try:
                    r = json.loads(l)
                except ValueError:
                    continue
                if r.get("cond") not in ("p12", "closed") or r["id"] not in items or not r.get("pick"):
                    continue
                if r.get("status", "completed") != "completed":
                    continue
                ans[r["model"]][r["cond"]][r["id"]] = r["pick"]
                if k == 0:
                    PRIMARY.add(r["model"])
    return ans


def split_tables(title, grp, kind, items, ans, out, names=("both relations stated", "at least one not stated")):
    """grp: item -> "stated" | "not stated"; kind: item -> finer label of the not-stated items."""
    S = [i for i, g in grp.items() if g == "stated"]
    N = [i for i, g in grp.items() if g == "not stated"]
    fam = [i for i, it in items.items() if it.get("kind") != "hop1" and it["state_1"] == "named" and it["state_2"] == "family"]
    out.append(f"=== {title}")
    out.append(f"entity-level items: {len(S)} with {names[0]}, {len(N)} with {names[1]} "
               f"({', '.join(f'{k} {n}' for k, n in sorted(Counter(kind[i] for i in N).items()))})")
    if not S or not N:
        out.append("one of the two groups is empty: no split\n")
        return
    for control in (False, True):
        out.append("")
        out.append("-- " + ("knowledge control: a model's answer counts only where it does not answer the item correctly with no passage"
                            if control else "all answers"))
        out.append(f"{'model':<34}{'stated':>9}{'not stated':>12}{'diff':>8}{'95% interval':>20}{'category':>10}"
                   f"{'answered: stated':>18}{'not stated':>12}{'items':>7}")
        pool = {"stated": defaultdict(list), "not stated": defaultdict(list), "fam": defaultdict(list)}
        nm = 0
        for m in sorted(ans):
            both, closed = ans[m]["p12"], ans[m]["closed"]
            ok = lambda i: i in both and not (control and closed.get(i) == items[i]["answer"])  # noqa: E731
            if control and not closed:
                continue
            o = {"stated": {i: [outcome(items[i], both[i])] for i in S if ok(i)},
                 "not stated": {i: [outcome(items[i], both[i])] for i in N if ok(i)},
                 "fam": {i: [outcome(items[i], both[i])] for i in fam if ok(i)}}
            if not o["stated"] or not o["not stated"]:
                continue
            if m in PRIMARY:
                nm += 1
                for g in pool:
                    for i, v in o[g].items():
                        pool[g][i] += v
            fs, fn = flat(o["stated"].values()), flat(o["not stated"].values())
            out.append(f"{m:<34}{pc(prec(fs))}{pc(prec(fn), 12)}{iv(boot_diff(o['stated'], o['not stated']))}"
                       f"{pc(prec(flat(o['fam'].values())), 10)}{pc(answered(fs), 18)}{pc(answered(fn), 12)}"
                       f"{len(o['stated']) + len(o['not stated']):>7}")
        if not nm:
            out.append("(no model has answers for this)")
            continue
        fs, fn = flat(pool["stated"].values()), flat(pool["not stated"].values())
        out.append(f"{f'the {nm} open models pooled':<34}{pc(prec(fs))}{pc(prec(fn), 12)}{iv(boot_diff(pool['stated'], pool['not stated']))}"
                   f"{pc(prec(flat(pool['fam'].values())), 10)}{pc(answered(fs), 18)}{pc(answered(fn), 12)}"
                   f"{len(pool['stated']) + len(pool['not stated']):>7}")
        v, lo, hi = boot_diff(pool["not stated"], pool["fam"])
        out.append(f"not stated minus category-level: {iv((v, lo, hi)).strip()}"
                   "   (name matching alone predicts stated = not stated, both far above category-level)")
        if not control:
            out.append("")
            out.append(f"{'pooled, by domain':<34}{'stated':>9}{'not stated':>12}{'diff':>8}{'95% interval':>20}{'items: stated':>15}{'not stated':>12}")
            for g in sorted({items[i]["graph"] for i in grp}):
                a_ = {i: v for i, v in pool["stated"].items() if items[i]["graph"] == g}
                b_ = {i: v for i, v in pool["not stated"].items() if items[i]["graph"] == g}
                out.append(f"{g:<34}{pc(prec(flat(a_.values())))}{pc(prec(flat(b_.values())), 12)}{iv(boot_diff(a_, b_))}"
                           f"{len(a_):>15}{len(b_):>12}")
            out.append("")
            out.append(f"{'pooled, by what the passages do':<34}{'precision':>11}{'answered':>10}{'items':>7}")
            for k in ["stated"] + sorted(set(kind[i] for i in N)):
                sub = pool["stated"] if k == "stated" else {i: v for i, v in pool["not stated"].items() if kind[i] == k}
                out.append(f"{k:<34}{pc(prec(flat(sub.values())), 11)}{pc(answered(flat(sub.values())), 10)}{len(sub):>7}")
            out.append(f"{'category-level items (reference)':<34}{pc(prec(flat(pool['fam'].values())), 11)}"
                       f"{pc(answered(flat(pool['fam'].values())), 10)}{len(pool['fam']):>7}")
    out.append("")


def worst(v):
    """The weaker of the two hops' labels, for the breakdown: reversed > other > mention > stated."""
    for k in ("reversed", "other", "mention"):
        if k in (v["hop1_relation"], v["hop2_relation"]):
            return k
    return "stated"


def split(a):
    items = read_items(a.items)
    ans = read_answers([a.answers] + ([a.api_answers] if a.api_answers else []), items)
    out = ["Relation split: multiple choice, both passages, entity-level items (both hops name their target).",
           "stated: both passages state the asked relation. not stated: at least one passage states it reversed, states "
           "another relation, or only names the entity.", ""]
    sources = []
    hum = human_labels(a.dir, a.filled)[0] if a.filled else {}
    mods = model_labels(a.dir)
    if hum:
        sources.append((f"Relation labels from the sheets ({len(hum)} audited items)", hum))
    for name in a.labeler:
        if name not in mods:
            sys.exit(f"no labels from {name} in {a.dir}; labelers there: {', '.join(mods) or 'none'}")
        sources.append((f"Relation labels by {name} ({len(mods[name]):,} items)", mods[name]))
    if not sources:
        sys.exit(f"no relation labels: put the filled sheets in {a.dir}/filled, or name a labeler with --labeler")
    for title, lab in sources:
        lab = {i: v for i, v in lab.items() if i in items}
        grp = {i: "stated" if worst(v) == "stated" else "not stated" for i, v in lab.items()}
        split_tables(title, grp, {i: worst(v) for i, v in lab.items()}, items, ans, out)
    out.append("Precision counts answers only (Not enough information left out). Intervals: 95%, items resampled 2,000 times "
               "within each group; pooled rows take the open models only and resample an item's answers from all of them "
               "together. Closed models, when their answers are present, have their own rows.")
    text = "\n".join(out)
    print(text)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text + "\n")


# ------------------------------------------------------------------------------------------------ quick
def quick(a):
    """A first look from the first audit, before any new labels: entity-level items that both annotators resolved
    from the passages alone against those at least one could not."""
    items = read_items(a.items)
    key = {r["audit_id"]: r for r in csv.DictReader(open(a.labels_key, encoding="utf-8"))}
    sheets = [read_filled(p) for p in a.resolve]
    grp, kind = {}, {}
    for aid, k in key.items():
        if k.get("label") != "named" or k["item"] not in items:
            continue
        vals = [(s[aid].get("passages_answer") or "").strip().lower() for s in sheets if aid in s]
        if not vals:
            continue
        ok = all(v == k["passages_answer"].lower() for v in vals)
        grp[k["item"]] = "stated" if ok else "not stated"
        kind[k["item"]] = "resolved by every annotator" if ok else "an annotator could not tell"
    ans = read_answers([a.answers] + ([a.api_answers] if a.api_answers else []), items)
    out = ["First look from the first audit (very few items: read the direction, not the size).",
           "Here stated = every annotator picked the right option from the passages alone; not stated = at least one "
           "answered cannot tell.", ""]
    split_tables(f"Entity-level items of the first audit ({len(grp)})", grp, kind, items, ans, out,
                 names=("the answer picked by every annotator", "cannot tell from at least one"))
    text = "\n".join(out)
    print(text)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("make")
    p.add_argument("--items", nargs="+", required=True)
    p.add_argument("--labels-key", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--batch", type=int, default=1, help="2 for a second sheet: new items only, ids continue")
    p.add_argument("--quota", default="", help="items to take first from some domains, e.g. globi=999,primekg=60")
    p.add_argument("--second", type=float, default=0.0, help="share of the rows also written to a sheet for a second annotator")
    p = sub.add_parser("fix")
    p.add_argument("--items", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("classify")
    p.add_argument("--items", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="claude-haiku-5-5")
    p.add_argument("--effort", default="low")
    p.add_argument("--max-cost", type=float, default=1.0)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--audited-only", action="store_true", help="only the items of the relation sheets")
    p.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    p.add_argument("--anthropic-url", default=os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1"))
    p = sub.add_parser("score")
    p.add_argument("--dir", required=True)
    p.add_argument("--items", nargs="*", default=[])
    p.add_argument("--filled", nargs="*", default=[])
    p = sub.add_parser("split")
    p.add_argument("--items", nargs="+", required=True)
    p.add_argument("--dir", required=True)
    p.add_argument("--filled", nargs="*", default=[])
    p.add_argument("--answers", required=True)
    p.add_argument("--api-answers", default="")
    p.add_argument("--labeler", nargs="*", default=[], help="model labelers to add, by the name `score` prints")
    p.add_argument("--out", default="")
    p = sub.add_parser("quick")
    p.add_argument("--items", nargs="+", required=True)
    p.add_argument("--labels-key", required=True)
    p.add_argument("--resolve", nargs="+", required=True)
    p.add_argument("--answers", required=True)
    p.add_argument("--api-answers", default="")
    p.add_argument("--out", default="")
    a = ap.parse_args()
    {"make": make, "classify": classify, "score": score, "split": split, "quick": quick, "fix": fix}[a.cmd](a)


if __name__ == "__main__":
    main()
