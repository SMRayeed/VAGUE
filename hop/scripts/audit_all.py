#!/usr/bin/env python3
"""Everything from the audits in one report: people, the two LLM auditors and the models, on the same questions.

    python3 audit_all.py --human-dir eval4/audit_human --llm-dir eval4/audit --llm-guess eval4/audit/filled_bg \\
        --items 'eval4/option_check/items_clean/*.jsonl' --answers eval4/answers --api-answers eval4/api_batch/answers \\
        --no-guess R:H006,H024,H048,H060 --out eval4/audit_human/audit_all.txt

Raters. A person: <human-dir>/filled/resolve_<code>.csv (strict answer, note, best_guess) and labels_<code>.csv
(hop1_state, hop2_state, reads_well). An LLM auditor: <llm-guess>/resolve_<code>.csv with a best_guess column, on the
first audit's sheet. Keys: <human-dir>/audit_labels_key.csv and <llm-dir>/audit_labels_key.csv (pipeline labels, gold
letter, item id). Only questions still in --items (the cleaned benchmark) are scored.

Sections
  1. Rows scored per rater and question type.
  2. People against the pipeline's hop states: agreement, kappa, confusion (sheet 2).
  3. Strict answer from the passages alone, by question type: right letter, wrong letter, cannot tell.
  4. Forced guess (best_guess), by question type and by second-hop state: right of n with a 95% interval; chance is 20%.
     Also on the rows the rater marked cannot tell.
  5. The models on each rater's questions: correct / wrong / declined with both passages, and correct with no passage
     (what a model knows without the text), next to the rater's forced guess.
  6. Raters on shared questions: same strict decision, same guess.
  7. reads_well, and rows whose note flags a problem.
--no-guess takes rater:ids whose best_guess is left out (looked up, or filled after the answers were shown).
Standard library only.
"""
import argparse
import csv
import glob
import json
import os
import re
from collections import Counter, defaultdict

TYPES = [("named", "entity-level"), ("family-only, confirmable", "category, lookup-resolvable"),
         ("family-only, underdetermined", "category, underdetermined"), ("silent", "absent")]
TNAME = dict(TYPES)
SNAME = {"named": "entity-level", "family": "category-level", "silent": "absent"}


def answer(v):
    v = (v or "").strip().lower()
    if not v:
        return ""
    return "cannot tell" if "cannot" in v or "tell" in v else v.upper()[:1]


def state(v):
    v = (v or "").strip().lower()
    return {"entity": "named", "entity-level": "named", "category": "family", "category-level": "family", "absent": "silent"}.get(v, v)


def read(p):
    raw = open(p, encoding="utf-8-sig", newline="").read()
    head = raw.split("\n", 1)[0]
    return {r["audit_id"].strip(): r for r in csv.DictReader(raw.splitlines(True), delimiter="\t" if head.count("\t") > head.count(",") else ",")
            if (r.get("audit_id") or "").strip()}


def wilson(k, n):
    if not n:
        return float("nan"), float("nan")
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return 100 * max(0, c - h), 100 * min(1, c + h)


def share(k, n, ci=False):
    if not n:
        return "--"
    s = f"{k} of {n} ({100 * k / n:.0f}%)"
    if ci:
        lo, hi = wilson(k, n)
        s += f" [{lo:.0f} to {hi:.0f}]"
    return s


def kappa(x, y):
    n = len(x)
    if not n:
        return float("nan"), float("nan")
    po = sum(p == q for p, q in zip(x, y)) / n
    cx, cy = Counter(x), Counter(y)
    pe = sum(cx[k] * cy[k] for k in cx) / (n * n)
    return 100 * po, ((po - pe) / (1 - pe) if pe < 1 else 1.0)


def code_of(path, prefix):
    return re.sub(r"\.csv$", "", os.path.basename(path))[len(prefix):].lstrip("_") or "?"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--human-dir", required=True)
    ap.add_argument("--llm-dir", default="")
    ap.add_argument("--llm-guess", default="", help="folder with the LLM auditors' resolve_<code>.csv that hold best_guess")
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--answers", default="")
    ap.add_argument("--api-answers", default="")
    ap.add_argument("--no-guess", nargs="*", default=[], help="rater:id,id,... whose best_guess is left out")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    items = {}
    for p in sorted({f for x in a.items for f in glob.glob(x)}):
        for l in open(p, encoding="utf-8"):
            if l.strip():
                it = json.loads(l)
                items[it["id"]] = it
    if not items:
        raise SystemExit("no questions found for --items")
    skip = defaultdict(set)
    for spec in a.no_guess:
        r, ids = spec.split(":", 1)
        skip[r].update(x.strip() for x in ids.split(",") if x.strip())

    raters = []                                           # dict(code, kind, key, resolve, labels)
    hkey_p = os.path.join(a.human_dir, "audit_labels_key.csv")
    if not os.path.exists(hkey_p):
        raise SystemExit(f"no key at {hkey_p}")
    hkey = read(hkey_p)
    for p in sorted(glob.glob(os.path.join(a.human_dir, "filled", "*resolve*.csv"))):
        c = code_of(p, "audit_resolve" if os.path.basename(p).startswith("audit_") else "resolve")
        lab = [q for q in glob.glob(os.path.join(a.human_dir, "filled", "*labels*.csv")) if re.sub(r"\.csv$", "", os.path.basename(q)).endswith(c)]
        raters.append(dict(code=c, kind="person", key=hkey, resolve=read(p), labels=read(lab[0]) if lab else {}))
    if a.llm_guess:
        lkey_p = os.path.join(a.llm_dir, "audit_labels_key.csv")
        if not os.path.exists(lkey_p):
            raise SystemExit(f"no key at {lkey_p} (give --llm-dir)")
        lkey = read(lkey_p)
        for p in sorted(glob.glob(os.path.join(a.llm_guess, "*resolve*.csv"))):
            c = code_of(p, "audit_resolve" if os.path.basename(p).startswith("audit_") else "resolve")
            raters.append(dict(code=c, kind="LLM auditor", key=lkey, resolve=read(p), labels={}))
    if not raters:
        raise SystemExit("no filled sheets found")

    def rows_of(r):
        """Scored rows of a rater: (audit id, key row), main questions still in the benchmark."""
        return [(i, k) for i, k in r["key"].items() if i in r["resolve"] and k.get("kind", "main") != "hop1"
                and k.get("label") in TNAME and k["item"] in items]

    out = ["Audit report: people, LLM auditors and models on the same questions.",
           f"Questions in the benchmark (cleaned): {len(items):,}. Rows outside it are not scored.", ""]
    out.append("=== 1. Rows scored")
    out.append(f"{'rater':<22}{'kind':<13}{'in sheet':>9}{'scored':>8}" + "".join(f"{n[:22]:>24}" for _, n in TYPES))
    for r in raters:
        rs = rows_of(r)
        c = Counter(k["label"] for _, k in rs)
        out.append(f"{r['code']:<22}{r['kind']:<13}{len(r['resolve']):>9}{len(rs):>8}" + "".join(f"{c[t]:>24}" for t, _ in TYPES))
        dropped = [i for i, k in r["key"].items() if i in r["resolve"] and k["item"] not in items]
        if dropped:
            out.append(f"{'':<22}not in the cleaned benchmark: {len(dropped)} ({', '.join(sorted(dropped)[:12])}{' ...' if len(dropped) > 12 else ''})")

    out += ["", "=== 2. People against the pipeline's hop states (sheet 2)"]
    for r in raters:
        if not r["labels"]:
            continue
        rs = [(i, k) for i, k in r["key"].items() if i in r["labels"] and k["item"] in items]
        for col, title in (("hop1_state", "first hop"), ("hop2_state", "second hop")):
            pairs = [(state(k[col]), state(r["labels"][i].get(col))) for i, k in rs if state(r["labels"][i].get(col)) in SNAME]
            po, ka = kappa([x for x, _ in pairs], [y for _, y in pairs])
            out.append(f"{r['code']}, {title}: agreement {po:.1f}%, kappa {ka:.2f}, n = {len(pairs)}")
            out.append(f"    {'pipeline / person':<20}" + "".join(f"{SNAME[s]:>16}" for s in SNAME))
            cm = Counter(pairs)
            for s in SNAME:
                out.append(f"    {SNAME[s]:<20}" + "".join(f"{cm[(s, t)]:>16}" for t in SNAME))
    people = [r for r in raters if r["labels"]]
    for x in range(len(people)):
        for y in range(x + 1, len(people)):
            p, q = people[x], people[y]
            for col, title in (("hop1_state", "first hop"), ("hop2_state", "second hop")):
                ids = [i for i in p["labels"] if i in q["labels"] and p["key"][i]["item"] in items]
                po, ka = kappa([state(p["labels"][i].get(col)) for i in ids], [state(q["labels"][i].get(col)) for i in ids])
                out.append(f"{p['code']} against {q['code']}, {title}: agreement {po:.1f}%, kappa {ka:.2f}, n = {len(ids)}")

    out += ["", "=== 3. Strict answer from the passages alone, by question type"]
    out.append(f"{'rater':<22}{'question type':<30}{'n':>5}{'right letter':>18}{'wrong letter':>18}{'cannot tell':>18}{'right, of letters':>20}")
    for r in raters:
        for t, n in TYPES:
            v = [(answer(r["resolve"][i].get("passages_answer")), k["passages_answer"]) for i, k in rows_of(r) if k["label"] == t]
            v = [(x, g) for x, g in v if x]
            if not v:
                continue
            ri = sum(x == g for x, g in v)
            ct = sum(x == "cannot tell" for x, _ in v)
            wr = len(v) - ri - ct
            out.append(f"{r['code']:<22}{n:<30}{len(v):>5}{share(ri, len(v)):>18}{share(wr, len(v)):>18}{share(ct, len(v)):>18}{share(ri, ri + wr):>20}")

    def guesses(r, pred=lambda k: True, only_ct=False):
        v = []
        for i, k in rows_of(r):
            g = answer(r["resolve"][i].get("best_guess"))
            if i in skip[r["code"]] or g not in tuple("ABCDE") or not pred(k):
                continue
            if only_ct and answer(r["resolve"][i].get("passages_answer")) != "cannot tell":
                continue
            v.append(g == k["passages_answer"])
        return sum(v), len(v)

    out += ["", "=== 4. Forced guess (best_guess): right of n, with a 95% interval; chance is 20%"]
    out.append(f"{'rater':<22}{'question type':<30}{'all rows':>30}{'rows marked cannot tell':>30}")
    for r in raters:
        if not any(answer(x.get("best_guess")) for x in r["resolve"].values()):
            continue
        for t, n in TYPES:
            k1, n1 = guesses(r, lambda k: k["label"] == t)
            k2, n2 = guesses(r, lambda k: k["label"] == t, True)
            if n1:
                out.append(f"{r['code']:<22}{n:<30}{share(k1, n1, True):>30}{share(k2, n2, True):>30}")
        k1, n1 = guesses(r, lambda k: k["label"].startswith("family"))
        out.append(f"{r['code']:<22}{'category-level, both kinds':<30}{share(k1, n1, True):>30}")
        if skip[r["code"]]:
            out.append(f"{'':<22}left out: {', '.join(sorted(skip[r['code']]))}")
    out.append("by the pipeline's second-hop state, first hop entity-level only (the paper's main comparison):")
    for r in raters:
        line = f"{r['code']:<22}"
        for s in SNAME:
            k1, n1 = guesses(r, lambda k: state(k["hop1_state"]) == "named" and state(k["hop2_state"]) == s)
            line += f"{SNAME[s] + ': ' + share(k1, n1, True):>42}"
        out.append(line)

    ans = defaultdict(lambda: defaultdict(dict))          # group -> (model, cond) -> item -> outcome
    for g, d in (("nine open models", a.answers), ("frontier models", a.api_answers)):
        if not d:
            continue
        for p in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
            for l in open(p, encoding="utf-8"):
                try:
                    x = json.loads(l)
                except ValueError:
                    continue
                it = items.get(x.get("id"))
                if not it or x.get("cond") not in ("p12", "closed") or not x.get("pick") or x.get("status", "completed") != "completed":
                    continue
                ans[g][(x["model"], x["cond"])].setdefault(x["id"], "correct" if x["pick"] == it["answer"] else "declined" if x["pick"] == it["nei"] else "wrong")
    if ans:
        out += ["", "=== 5. The models on each rater's questions (% of model and question pairs)",
                "both passages: correct / wrong / declined. no passage: correct, which is what the model knows without the text."]
        out.append(f"{'rater':<16}{'question type':<30}{'models':<20}{'correct':>9}{'wrong':>8}{'declined':>10}{'no passage, correct':>22}{'rater, forced guess':>24}")
        for r in raters:
            for t, n in TYPES:
                ids = [k["item"] for _, k in rows_of(r) if k["label"] == t]
                if not ids:
                    continue
                k1, n1 = guesses(r, lambda k: k["label"] == t)
                for g in ans:
                    o = [m[i] for (mod, cond), m in ans[g].items() if cond == "p12" for i in ids if i in m]
                    c = [m[i] for (mod, cond), m in ans[g].items() if cond == "closed" for i in ids if i in m]
                    if not o:
                        continue
                    f = lambda w, v: f"{100 * sum(x == w for x in v) / len(v):.1f}" if v else "--"   # noqa: E731
                    out.append(f"{r['code']:<16}{n:<30}{g:<20}{f('correct', o):>9}{f('wrong', o):>8}{f('declined', o):>10}{f('correct', c):>22}"
                               f"{(f'{100 * k1 / n1:.0f}% of {n1}' if n1 else '--'):>24}")

    out += ["", "=== 6. Raters on shared questions"]
    out.append(f"{'pair':<34}{'shared':>8}{'same strict decision':>24}{'both cannot tell':>20}{'same forced guess':>22}")
    for x in range(len(raters)):
        for y in range(x + 1, len(raters)):
            p, q = raters[x], raters[y]
            pi = {k["item"]: i for i, k in rows_of(p)}
            qi = {k["item"]: i for i, k in rows_of(q)}
            sh = [it for it in pi if it in qi]
            if not sh:
                continue
            sa = [(answer(p["resolve"][pi[it]].get("passages_answer")), answer(q["resolve"][qi[it]].get("passages_answer"))) for it in sh]
            sa = [(u, v) for u, v in sa if u and v]
            gg = [(answer(p["resolve"][pi[it]].get("best_guess")), answer(q["resolve"][qi[it]].get("best_guess"))) for it in sh
                  if pi[it] not in skip[p["code"]] and qi[it] not in skip[q["code"]]]
            gg = [(u, v) for u, v in gg if u in tuple("ABCDE") and v in tuple("ABCDE")]
            out.append(f"{p['code'] + ' and ' + q['code']:<34}{len(sh):>8}{share(sum(u == v for u, v in sa), len(sa)):>24}"
                       f"{share(sum(u == v == 'cannot tell' for u, v in sa), len(sa)):>20}{share(sum(u == v for u, v in gg), len(gg)):>22}")

    out += ["", "=== 7. reads_well and flagged notes"]
    for r in raters:
        if r["labels"]:
            c = Counter((x.get("reads_well") or "").strip().lower()[:1] for i, x in r["labels"].items() if r["key"].get(i, {}).get("item") in items)
            out.append(f"{r['code']}: reads well y {c['y']}, n {c['n']}, empty {c['']}")
        flag = re.compile(r"circular|loop|disambig|wrong page|same name|opposite|revers|weird|flaw", re.I)
        hits = sorted(i for i, x in list(r["resolve"].items()) + list(r["labels"].items()) if flag.search(x.get("note") or ""))
        if hits:
            out.append(f"{r['code']}: notes that flag a problem: {', '.join(sorted(set(hits)))}")
    text = "\n".join(out)
    print(text)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
