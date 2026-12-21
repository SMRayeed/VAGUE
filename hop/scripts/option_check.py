#!/usr/bin/env python3
"""Option check: is any distractor a broader or narrower form of the gold answer, or the category the passage names?

    python3 option_check.py --items 'eval4/items_*.jsonl' --work-roots work /other/work --out eval4/option_check \\
        [--obo go-basic.obo hp.obo mondo.obo] [--answers eval4/answers]

A question is flagged when one of its distractors is
  ancestor     a broader term of the gold answer in the hierarchy (so it is also true)
  descendant   a narrower term of the gold answer
  category     the category name the pipeline found in the passage (family_1 / family_2), or that name with one word
               added or removed ("regulation of cell cycle" against "regulation of cell cycle process")
Hierarchies: every parents_<type>.csv of the domain's work folder, followed to the root through all parents, plus the
is_a and part_of links of any --obo file. Writes flags.csv, items_clean/ (flagged questions left out) and, with
--answers, report_clean.txt from pilot_eval.py. Standard library only.
"""
import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict


def norm(t):
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def read_obo(path, par):
    name, ups, names = None, [], {}
    blocks, cur = [], None
    for line in open(path, encoding="utf-8", errors="replace"):
        line = line.rstrip("\n")
        if line.startswith("["):
            cur = {"id": None, "name": None, "up": []} if line == "[Term]" else None
            if cur is not None:
                blocks.append(cur)
        elif cur is not None:
            if line.startswith("id: "):
                cur["id"] = line[4:].strip()
            elif line.startswith("name: "):
                cur["name"] = line[6:].strip()
            elif line.startswith("is_a: "):
                cur["up"].append(line[6:].split("!")[0].strip())
            elif line.startswith("relationship: part_of "):
                cur["up"].append(line[22:].split("!")[0].strip())
    names = {b["id"]: norm(b["name"]) for b in blocks if b["id"] and b["name"]}
    n = 0
    for b in blocks:
        for u in b["up"]:
            if b["id"] in names and u in names:
                par[names[b["id"]]].add(names[u])
                n += 1
    return n


def ancestors(x, par, memo):
    if x in memo:
        return memo[x]
    seen, front = set(), [x]
    while front:
        nxt = []
        for n in front:
            for p in par.get(n, ()):
                if p not in seen:
                    seen.add(p)
                    nxt.append(p)
        front = nxt
    memo[x] = seen
    return seen


def near(a, b):
    """Same words, or one is the other plus or minus one word."""
    wa, wb = a.split(), b.split()
    if not wa or not wb or min(len(wa), len(wb)) < 2:
        return a == b and bool(a)
    if wa == wb:
        return True
    s, l = (wa, wb) if len(wa) < len(wb) else (wb, wa)
    return len(l) - len(s) == 1 and any(l[:i] + l[i + 1:] == s for i in range(len(l)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--work-roots", nargs="+", required=True)
    ap.add_argument("--obo", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--answers", default="")
    ap.add_argument("--judged", default="")
    a = ap.parse_args()
    files = sorted({f for x in a.items for f in glob.glob(x)})
    items = [(f, json.loads(l)) for f in files for l in open(f, encoding="utf-8") if l.strip()]
    obo_par = defaultdict(set)
    for p in a.obo:
        if os.path.exists(p):
            print(f"  {os.path.basename(p)}: {read_obo(p, obo_par):,} parent links")
    par = {}
    for g in sorted({it["graph"] for _f, it in items}):
        par[g] = defaultdict(set, {k: set(v) for k, v in obo_par.items()})
        n = 0
        for r in a.work_roots:
            for p in glob.glob(os.path.join(r, g, "parents_*.csv")):
                for row in csv.DictReader(open(p, encoding="utf-8")):
                    par[g][norm(row["child"])].add(norm(row["parent"]))
                    n += 1
        print(f"  {g}: {n:,} parent links from the work folder")
    memo = defaultdict(dict)
    flags = {}
    for _f, it in items:
        opts = it["options"][:-1]
        try:
            gold = opts["ABCDEF".index(it["answer"])]
        except (ValueError, IndexError):
            continue
        g, gn = it["graph"], None
        gn = norm(gold)
        up = ancestors(gn, par[g], memo[g])
        fam = [norm(it.get(k)) for k in ("family_1", "family_2") if it.get(k)]
        f = []
        for o in opts:
            on = norm(o)
            if on == gn:
                continue
            if on in up:
                f.append(("ancestor", o))
            elif gn in ancestors(on, par[g], memo[g]):
                f.append(("descendant", o))
            elif any(near(on, x) for x in fam):
                f.append(("category", o))
        if f:
            flags[it["id"]] = f
    os.makedirs(os.path.join(a.out, "items_clean"), exist_ok=True)
    with open(os.path.join(a.out, "flags.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["item", "graph", "kind", "state_1", "state_2", "gold answer", "flag", "distractor", "category in passage"])
        for _f, it in items:
            for kind, o in flags.get(it["id"], []):
                w.writerow([it["id"], it["graph"], it.get("kind", "main"), it["state_1"], it["state_2"],
                            it["options"]["ABCDEF".index(it["answer"])], kind, o, it.get("family_2") or it.get("family_1") or ""])
    for f in files:
        with open(os.path.join(a.out, "items_clean", os.path.basename(f)), "w", encoding="utf-8") as fh:
            for f2, it in items:
                if f2 == f and it["id"] not in flags:
                    fh.write(json.dumps(it) + "\n")
    tot = Counter((it["graph"], it.get("kind", "main")) for _f, it in items)
    hit = Counter((it["graph"], it.get("kind", "main")) for _f, it in items if it["id"] in flags)
    kinds = Counter((it["graph"], k) for _f, it in items for k in {x for x, _o in flags.get(it["id"], [])})
    print(f"\n{'domain':<12}{'kind':<7}{'questions':>10}{'flagged':>9}{'share':>8}{'ancestor':>10}{'descendant':>12}{'category':>10}")
    for (g, k), n in sorted(tot.items()):
        gk = {x: sum(1 for _f, it in items if it["graph"] == g and it.get("kind", "main") == k
                     and any(y == x for y, _o in flags.get(it["id"], []))) for x in ("ancestor", "descendant", "category")}
        print(f"{g:<12}{k:<7}{n:>10,}{hit[(g, k)]:>9,}{100 * hit[(g, k)] / n:>7.1f}%{gk['ancestor']:>10}{gk['descendant']:>12}{gk['category']:>10}")
    print(f"{'all':<19}{len(items):>10,}{len(flags):>9,}{100 * len(flags) / max(1, len(items)):>7.1f}%")
    st = Counter((it["graph"], it["state_2"]) for _f, it in items if it["id"] in flags and it.get("kind", "main") == "main")
    all_st = Counter((it["graph"], it["state_2"]) for _f, it in items if it.get("kind", "main") == "main")
    print("\nflagged main questions by second-hop state: " + "; ".join(
        f"{g} {s} {n} of {all_st[(g, s)]}" for (g, s), n in sorted(st.items())))
    print(f"wrote {a.out}/flags.csv and {a.out}/items_clean/")
    if a.answers:
        here = os.path.dirname(os.path.abspath(__file__))
        cmd = [sys.executable, os.path.join(here, "pilot_eval.py"), "report", "--items"] + \
            sorted(glob.glob(os.path.join(a.out, "items_clean", "*.jsonl"))) + \
            ["--answers", a.answers, "--out", os.path.join(a.out, "report_clean.txt")] + (["--judged", a.judged] if a.judged else [])
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        print(f"report on the clean questions: {a.out}/report_clean.txt")


if __name__ == "__main__":
    main()
