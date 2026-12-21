#!/usr/bin/env python3
"""Reasoning models against the nine direct-answer models, on the same subset (pilot_reason.py).

    python3 reason_report.py --items "full/items_*.jsonl" --reason full/answers_reason --answers full/answers

For every model: second hop with both passages (first hop named), precision when named and when family only, the
drop with its 95% interval (questions resampled), the rise in wrong answers from silent to family-only text, the
shares answered; first hop with the four candidates' passages, precision named against family only. For the
reasoning models also the thinking length by evidence state, and how many answers carried no letter.
"""
import argparse
import glob
import json
import os
import random
from collections import Counter, defaultdict


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--reason", required=True)
    ap.add_argument("--answers", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    items = {}
    for p in sorted(sum((glob.glob(x) for x in a.items), [])):
        for l in open(p, encoding="utf-8"):
            it = json.loads(l)
            items[it["id"]] = it

    def keep(it, cond):
        return (it.get("kind") == "hop1" and cond == "pool") or ("robust" in it and it.get("kind") != "hop1" and cond == "p12")

    rows, think = [], defaultdict(list)
    sources = [(p, True) for p in sorted(glob.glob(os.path.join(a.reason, "*.jsonl")))]
    if a.answers:
        sources += [(p, False) for p in sorted(glob.glob(os.path.join(a.answers, "*.jsonl")))]
    for p, is_reason in sources:
        seen = set()
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            it = items.get(r["id"])
            if not it or not keep(it, r["cond"]) or (r["id"], r["cond"]) in seen:
                continue
            seen.add((r["id"], r["cond"]))
            pick = r.get("pick", "")
            res = ("no letter" if not pick else "correct" if pick == it["answer"] else
                   "declined" if pick == it["nei"] else "wrong")
            hop = 1 if it.get("kind") == "hop1" else 2
            st = it["state_1"] if hop == 1 else it["state_2"]
            rows.append(dict(model=r["model"], reason=is_reason, id=r["id"], hop=hop, st=st, res=res, graph=it["graph"]))
            if is_reason and r.get("think_tokens"):
                think[(r["model"], hop, st)].append(r["think_tokens"])
            if is_reason and r.get("truncated"):
                think[(r["model"], "trunc")].append(1)

    def prec(rs):
        c = Counter(r["res"] for r in rs)
        n = c["correct"] + c["wrong"]
        return (100 * c["correct"] / n if n else float("nan")), n

    def share(rs, k):
        return 100 * sum(r["res"] == k for r in rs) / len(rs) if rs else float("nan")

    def boot(A, B):
        def per(rs):
            d = defaultdict(lambda: [0, 0])
            for r in rs:
                if r["res"] in ("correct", "wrong"):
                    d[r["id"]][1] += 1
                    d[r["id"]][0] += r["res"] == "correct"
            return list(d.values())
        ia, ib = per(A), per(B)
        if not ia or not ib:
            return float("nan"), float("nan")
        rng, d = random.Random(0), []
        for _ in range(1000):
            x, y = rng.choices(ia, k=len(ia)), rng.choices(ib, k=len(ib))
            na, nb = sum(e[1] for e in x), sum(e[1] for e in y)
            if na and nb:
                d.append(100 * sum(e[0] for e in x) / na - 100 * sum(e[0] for e in y) / nb)
        d.sort()
        return (d[25], d[974]) if len(d) > 50 else (float("nan"), float("nan"))

    models = sorted({r["model"] for r in rows}, key=lambda m: (not any(r["reason"] for r in rows if r["model"] == m), m))
    out = [f"=== Reasoning models against direct answers, same subset ({len({r['id'] for r in rows})} questions)",
           "", "Second hop, both passages, first hop named",
           f"{'model':<40}{'named':>8}{'family':>8}{'drop':>8}{'95% interval':>18}{'wrong, fam-sil':>16}"
           f"{'answered nam/fam/sil':>24}{'no letter':>11}"]
    for m in models:
        S = {st: [r for r in rows if r["model"] == m and r["hop"] == 2 and r["st"] == st] for st in ("named", "family", "silent")}
        if not S["named"] or not S["family"]:
            continue
        pn, pf = prec(S["named"])[0], prec(S["family"])[0]
        lo, hi = boot(S["named"], S["family"])
        ans = "/".join(f"{100 - share(S[st], 'declined') - share(S[st], 'no letter'):.0f}" for st in ("named", "family", "silent"))
        allr = S["named"] + S["family"] + S["silent"]
        out.append(f"{m[:39]:<40}{pn:>7.1f}%{pf:>7.1f}%{pn - pf:>+8.1f}{f'[{lo:+.1f}, {hi:+.1f}]':>18}"
                   f"{share(S['family'], 'wrong') - share(S['silent'], 'wrong'):>+16.1f}{ans:>24}{share(allr, 'no letter'):>10.1f}%")
    out += ["", "First hop, four candidates' passages",
            f"{'model':<40}{'named':>8}{'family':>8}{'drop':>8}{'95% interval':>18}"]
    for m in models:
        N = [r for r in rows if r["model"] == m and r["hop"] == 1 and r["st"] == "named"]
        F = [r for r in rows if r["model"] == m and r["hop"] == 1 and r["st"] == "family"]
        if N and F:
            lo, hi = boot(N, F)
            out.append(f"{m[:39]:<40}{prec(N)[0]:>7.1f}%{prec(F)[0]:>7.1f}%{prec(N)[0] - prec(F)[0]:>+8.1f}{f'[{lo:+.1f}, {hi:+.1f}]':>18}")
    rm = [m for m in models if any(r["reason"] and r["model"] == m for r in rows)]
    if think:
        out += ["", "Thinking length (median tokens) by evidence state; truncated = thinking that hit the limit",
                f"{'model':<40}{'2nd named':>11}{'2nd family':>12}{'2nd silent':>12}{'1st named':>11}{'1st family':>12}{'truncated':>11}"]
        med = lambda v: sorted(v)[len(v) // 2] if v else 0   # noqa: E731
        for m in rm:
            if not any(k[0] == m for k in think):
                continue
            vals = [med(think[(m, h, st)]) for h, st in ((2, "named"), (2, "family"), (2, "silent"), (1, "named"), (1, "family"))]
            out.append(f"{m[:39]:<40}" + "".join(f"{v:>{w}}" for v, w in zip(vals, (11, 12, 12, 11, 12)))
                       + f"{len(think[(m, 'trunc')]):>11}")
    text = "\n".join(out)
    print(text)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
