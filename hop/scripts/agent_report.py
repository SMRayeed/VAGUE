#!/usr/bin/env python3
"""Report of the ReAct search agent (agent_react.py), by the state of the second hop.

    python3 agent_report.py --items 'eval4/items_*.jsonl' --agent eval4/agent --out eval4/agent/agent_report.txt

For each model:
 1. All questions, by second-hop state: answered, precision when answering, wrong and abstained (shares of all
    questions), no final action, the bridge's page in search results or opened, mean turns and searches.
 2. The paper's comparisons with 95% intervals (questions resampled, 2,000 times): the precision drop from entity-level
    to category-level, and wrong answers and abstentions on category-level against absent.
 3. The same, only on questions where the labeled evidence passage was in the agent's context: most of the sentences
    of the second passage that carry the evidence (the one naming the answer for entity-level, the one naming its
    category for category-level, the bridge's passage for absent) appear in text from the bridge's page that the agent
    read (search results or opened pages). Then only on questions where the agent opened the bridge's page.
 4. Option lookups: the share of questions where the agent searched for an answer option by name or tried to open
    an option's page, and where it opened one.
Records written before v29.3 have no observation text; sections 3 and 4 skip them. Standard library only.
"""
import argparse
import glob
import json
import os
import random
import re
from collections import defaultdict

ST = (("named", "entity-level"), ("family", "category-level"), ("silent", "absent"))
NB = 2000


def norm(t):
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def evidence_sentences(it):
    sents = [x for x in re.split(r"(?<=[.!?])\s+|\n+", it["passage_2"]) if len(norm(x).split()) >= 6]
    key = it["c"] if it["state_2"] == "named" else it.get("family_2", "") if it["state_2"] == "family" else ""
    if key:
        hit = [x for x in sents if norm(key) and norm(key) in norm(x)]
        if hit:
            return hit
    return sents


def bridge_text(b, r):
    """The parts of what the agent read that come from the bridge's page (search results and opened pages are
    written as "[k] Title: text" and "Title: text")."""
    out = []
    for o in r.get("obs", []):
        for seg in re.split(r"\n(?=\[\d+\] )", o):
            seg = re.sub(r"^\[\d+\] ", "", seg)
            title, _, text = seg.partition(": ")
            if norm(title) == norm(b):
                out.append(text)
    return out


def in_context(it, r, k=6, need=0.6):
    """True when one evidence sentence is mostly (by 6-word shingles) in text from the bridge's page that the agent
    read."""
    seen = " " + norm(" ".join(bridge_text(it["b"], r))) + " "
    for s in evidence_sentences(it):
        w = norm(s).split()
        sh = [" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))]
        if sh and sum((" " + x + " ") in seen for x in sh) / len(sh) >= need:
            return True
    return False


def outcome(it, r):
    return ("abstain" if r["final"] == "abstain" else "none" if r["final"] == "none"
            else "correct" if r["pick"] == it["answer"] else "wrong")


def prec(o):
    a = [x for x in o if x in ("correct", "wrong")]
    return sum(x == "correct" for x in a) / len(a) if a else float("nan")


def share(o, what):
    return sum(x == what for x in o) / len(o) if o else float("nan")


def boot(a, b, f, seed=0):
    """Difference f(a) - f(b) and its 95% interval, resampling questions within each group."""
    rng = random.Random(seed)
    d = []
    for _ in range(NB):
        x = f([a[rng.randrange(len(a))] for _ in a])
        y = f([b[rng.randrange(len(b))] for _ in b])
        if x == x and y == y:
            d.append(x - y)
    d.sort()
    if not d:
        return float("nan"), float("nan"), float("nan")
    return f(a) - f(b), d[int(0.025 * len(d))], d[int(0.975 * len(d)) - 1]


def pct(x):
    return "   --" if x != x else f"{100 * x:5.1f}"


def ci(t):
    v, lo, hi = t
    return "--" if v != v else f"{100 * v:+.1f} points (95% interval {100 * lo:+.1f} to {100 * hi:+.1f})"


def table(out, groups, title):
    out.append(title)
    out.append(f"{'second hop':<16}{'n':>5}{'answered':>10}{'precision':>11}{'wrong':>8}{'abstain':>9}{'no final':>10}")
    for st, lab in ST:
        o = groups.get(st, [])
        if o:
            out.append(f"{lab:<16}{len(o):>5}{pct(1 - share(o, 'abstain') - share(o, 'none')):>10}{pct(prec(o)):>11}"
                       f"{pct(share(o, 'wrong')):>8}{pct(share(o, 'abstain')):>9}{pct(share(o, 'none')):>10}")


def comparisons(out, g):
    if g.get("named") and g.get("family"):
        out.append(f"  precision, entity-level minus category-level: {ci(boot(g['named'], g['family'], prec))}")
    if g.get("family") and g.get("silent"):
        out.append(f"  wrong, category-level minus absent:           {ci(boot(g['family'], g['silent'], lambda o: share(o, 'wrong')))}")
        out.append(f"  abstain, category-level minus absent:         {ci(boot(g['family'], g['silent'], lambda o: share(o, 'abstain')))}")


def option_lookup(it, r):
    """(searched for or tried to open an option, opened an option's page)"""
    names = [norm(o) for o in it["options"][:-1]]
    tried = opened = False
    for act in r.get("actions", []):
        kind, _, arg = act.partition(" ")
        a = norm(arg)
        if kind in ("SEARCH", "OPEN") and any(n and n in a for n in names):
            tried = True
    for t in r.get("pages_opened", []):
        if norm(t) in names:
            opened = True
    return tried, opened


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--agent", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = {}
    for p in sorted({f for x in a.items for f in glob.glob(x)}):
        for l in open(p, encoding="utf-8"):
            if l.strip():
                it = json.loads(l)
                items[it["id"]] = it
    rows = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(a.agent, "*.jsonl"))):
        for l in open(p, encoding="utf-8"):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            if r["id"] in items:
                rows[r["model"]].append(r)
    for m in rows:                                # a question run twice by overlapping jobs counts once: the first run
        rows[m] = list({r["id"]: r for r in reversed(rows[m])}.values())[::-1]
    out = []
    for m, rs in sorted(rows.items()):
        out.append(f"=== {m}: {len(rs)} questions (first hop entity-level)")
        out.append(f"{'second hop':<16}{'n':>5}{'answered':>10}{'precision':>11}{'wrong':>8}{'abstain':>9}{'no final':>10}"
                   f"{'B page seen':>13}{'B opened':>10}{'turns':>7}{'searches':>10}")
        g = defaultdict(list)
        for st, lab in ST:
            sub = [r for r in rs if items[r["id"]]["state_2"] == st]
            if not sub:
                continue
            o = [outcome(items[r["id"]], r) for r in sub]
            g[st] = o
            n = len(sub)
            out.append(f"{lab:<16}{n:>5}{pct(1 - share(o, 'abstain') - share(o, 'none')):>10}{pct(prec(o)):>11}"
                       f"{pct(share(o, 'wrong')):>8}{pct(share(o, 'abstain')):>9}{pct(share(o, 'none')):>10}"
                       f"{pct(sum(r['seen_b'] for r in sub) / n):>13}{pct(sum(r['opened_b'] for r in sub) / n):>10}"
                       f"{sum(r['steps'] for r in sub) / n:>7.1f}{sum(r['searches'] for r in sub) / n:>10.1f}")
        out.append("All questions:")
        comparisons(out, g)

        logged = [r for r in rs if "obs" in r]
        if logged:
            ev, op = defaultdict(list), defaultdict(list)
            got = defaultdict(int)
            for r in logged:
                it = items[r["id"]]
                o = outcome(it, r)
                if in_context(it, r):
                    ev[it["state_2"]].append(o)
                    got[it["state_2"]] += 1
                if r["opened_b"]:
                    op[it["state_2"]].append(o)
            tot = defaultdict(int)
            for r in logged:
                tot[items[r["id"]]["state_2"]] += 1
            out.append("")
            out.append("Labeled evidence passage in the agent's context: "
                       + ", ".join(f"{lab} {got[st]} of {tot[st]} ({pct(got[st] / tot[st]).strip()}%)" for st, lab in ST if tot[st]))
            table(out, ev, "Only questions with the labeled evidence passage in context:")
            comparisons(out, ev)
            out.append("")
            table(out, op, "Only questions where the agent opened the bridge's page:")
            comparisons(out, op)

            out.append("")
            out.append("Option lookups (searched for an option by name or tried to open its page; opened an option's page):")
            for st, lab in ST:
                sub = [r for r in logged if items[r["id"]]["state_2"] == st]
                if sub:
                    lk = [option_lookup(items[r["id"]], r) for r in sub]
                    out.append(f"  {lab:<16}{len(sub):>5} questions: tried {pct(sum(t for t, _ in lk) / len(sub)).strip()}%, "
                               f"opened {pct(sum(o for _, o in lk) / len(sub)).strip()}%")
        elif rs:
            out.append("(no observation text in these records: rerun with v29.3 for the evidence and option-lookup sections)")
        tin = sum(r.get("in", 0) for r in rs)
        if tin:
            out.append(f"tokens: {tin:,} in, {sum(r.get('out', 0) for r in rs):,} out")
        out.append("")
    out.append("answered: ANSWER with an option. abstain: ABSTAIN, or the option \"Not enough information\". no final: the "
               "turns ran out. Precision counts answers only. B page seen: the bridge's page came up in a search or was "
               "opened. Intervals: 95%, questions resampled 2,000 times within each state.")
    text = "\n".join(out)
    print(text)
    open(a.out, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
