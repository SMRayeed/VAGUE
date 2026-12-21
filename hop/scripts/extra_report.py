#!/usr/bin/env python3
"""Reviewer controls from answers on disk: length control, forced choice, decline baselines.

    python3 extra_report.py --items 'eval4/option_check/items_clean/*.jsonl' --answers eval4/answers \\
        --scores eval4/answers_scores --pad-items eval4/length_control/items_pad.jsonl --pad-answers eval4/answers_pad \\
        --audit-key eval4/audit_human/audit_labels_key.csv --coverage 69.6 71.0 --out eval4/length_control/extra_report.txt

All sections: main questions, both passages. Sections that lack their input are skipped and say so.
  1. Naming baseline, no model: answer with the option whose name appears in a passage, decline otherwise.
  2. Length control: wrong answers on absent second hops with the original passage (about 600 characters) and with
     the passage lengthened to the others' length, against category-level second hops; first hop entity-level.
  3. Forced choice: the best of the five content options on every question (needs the scores run), by second-hop
     state, next to precision when answering; and on the human audit's questions.
  4. Decline baselines for the detect-then-decline tables: keep an answer only when the picked option is named in the
     second passage (string match), and a confidence threshold set to answer the same share of entity-level questions
     as each trained detector (--coverage, % of entity-level questions answered).
Intervals: 95%, questions resampled 2,000 times, all models' answers on a question kept together. Standard library only.
"""
import argparse
import csv
import glob
import json
import math
import os
import random
import re
from collections import defaultdict

ST = (("named", "entity-level"), ("family", "category-level"), ("silent", "absent"))
L = "ABCDEF"


def load_items(pats):
    out = {}
    for p in sorted({f for x in pats for f in glob.glob(x)}):
        for l in open(p, encoding="utf-8"):
            if l.strip():
                it = json.loads(l)
                if it.get("kind") != "hop1":
                    out[it["id"]] = it
    return out


def load_answers(d, items, cond="p12"):
    """model -> item -> row (first row kept)."""
    out = defaultdict(dict)
    for p in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        for l in open(p, encoding="utf-8"):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            if r.get("id") in items and r.get("cond") == cond and r.get("pick"):
                out[r["model"]].setdefault(r["id"], r)
    return out


def outcome(it, pick):
    return "correct" if pick == it["answer"] else "declined" if pick == it["nei"] else "wrong"


def named_in(text, name):
    name = re.sub(r"\s+", " ", name or "").strip().lower()
    if len(name) < 4:
        return False
    return re.search(r"(?<![a-z0-9])" + r"\s+".join(re.escape(w) for w in name.split()) + r"s?(?![a-z0-9])", (text or "").lower()) is not None


def pct(k, n):
    return "   --" if not n else f"{100 * k / n:5.1f}"


def boot(ids, f, n=2000, seed=7):
    """Interval of f(list of ids) when questions are resampled."""
    rng = random.Random(seed)
    ids = list(ids)
    if not ids:
        return float("nan"), float("nan")
    vals = sorted(v for v in (f([rng.choice(ids) for _ in ids]) for _ in range(n)) if v == v)
    return (vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]) if vals else (float("nan"), float("nan"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--scores", default="")
    ap.add_argument("--pad-items", default="")
    ap.add_argument("--pad-answers", default="")
    ap.add_argument("--trim-items", default="")
    ap.add_argument("--trim-answers", default="")
    ap.add_argument("--audit-key", default="")
    ap.add_argument("--coverage", nargs="*", type=float, default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = load_items(a.items)
    main_cmp = {i: it for i, it in items.items() if it["state_1"] == "named"}
    ans = load_answers(a.answers, items)
    models = sorted(ans)
    out = [f"Reviewer controls. Main questions: {len(items):,}; first hop entity-level: {len(main_cmp):,}; models: {len(models)}.", ""]

    # ---- 1. naming baseline
    out.append("=== 1. Naming baseline, no model: pick the option named in a passage, decline otherwise (first hop entity-level)")
    out.append(f"{'second hop':<16}{'n':>6}{'answered':>10}{'precision':>11}{'wrong':>8}")
    for s, sn in ST:
        ids = [i for i, it in main_cmp.items() if it["state_2"] == s]
        res = []
        for i in ids:
            it = items[i]
            hit = [k for k, o in enumerate(it["options"][:5]) if named_in(it["passage_2"], o) or named_in(it["passage_1"], o)]
            res.append("declined" if len(hit) != 1 else "correct" if L[hit[0]] == it["answer"] else "wrong")
        ansd = [r for r in res if r != "declined"]
        out.append(f"{sn:<16}{len(ids):>6}{pct(len(ansd), len(res)):>10}{pct(sum(r == 'correct' for r in ansd), len(ansd)):>11}{pct(sum(r == 'wrong' for r in res), len(res)):>8}")
    out.append("")

    # ---- 2. length control
    out.append("=== 2. Length control: absent second passage lengthened to the others' length (first hop entity-level)")
    if a.pad_items and a.pad_answers and os.path.exists(a.pad_items):
        pad = {}
        for l in open(a.pad_items, encoding="utf-8"):
            it = json.loads(l)
            pad[it["id"]] = it
        pans = load_answers(a.pad_answers, pad)
        pm = [m for m in models if m in pans]
        if not pm:
            out.append(f"no answers yet in {a.pad_answers}")
        else:
            A = [i for i in pad if pad[i]["state_1"] == "named" and i in main_cmp]
            C = [i for i, it in main_cmp.items() if it["state_2"] == "family"]
            ln0 = sum(len(items[i]["passage_2"]) for i in A) / max(1, len(A))
            ln1 = sum(len(pad[i]["passage_2"]) for i in A) / max(1, len(A))
            lnc = sum(len(items[i]["passage_2"]) for i in C) / max(1, len(C))
            out.append(f"absent questions lengthened: {len(A)} (second passage {ln0:.0f} characters before, {ln1:.0f} after; category-level passages {lnc:.0f})")
            out.append(f"{'model':<38}{'cat. wrong':>11}{'absent wrong':>14}{'lengthened':>12}{'gap, original':>15}{'gap, lengthened':>17}{'declined abs.':>15}{'lengthened':>12}")

            def rate(src, m, ids, what, bank):
                v = [outcome(bank[i], src[m][i]["pick"]) for i in ids if i in src[m]]
                return (sum(x == what for x in v) / len(v)) if v else float("nan")

            def pooled(src, ids, what, bank, ms):
                v = [outcome(bank[i], src[m][i]["pick"]) for m in ms for i in ids if i in src[m]]
                return (sum(x == what for x in v) / len(v)) if v else float("nan")
            for m in pm:
                cw, aw, pw = rate(ans, m, C, "wrong", items), rate(ans, m, A, "wrong", items), rate(pans, m, A, "wrong", pad)
                out.append(f"{m[:37]:<38}{100 * cw:>11.1f}{100 * aw:>14.1f}{100 * pw:>12.1f}{100 * (cw - aw):>15.1f}{100 * (cw - pw):>17.1f}"
                           f"{100 * rate(ans, m, A, 'declined', items):>15.1f}{100 * rate(pans, m, A, 'declined', pad):>12.1f}")
            cw, aw, pw = pooled(ans, C, "wrong", items, pm), pooled(ans, A, "wrong", items, pm), pooled(pans, A, "wrong", pad, pm)
            out.append(f"{'all ' + str(len(pm)) + ', pooled':<38}{100 * cw:>11.1f}{100 * aw:>14.1f}{100 * pw:>12.1f}{100 * (cw - aw):>15.1f}{100 * (cw - pw):>17.1f}"
                       f"{100 * pooled(ans, A, 'declined', items, pm):>15.1f}{100 * pooled(pans, A, 'declined', pad, pm):>12.1f}")
            rng = random.Random(11)
            g0, g1, d = [], [], []
            for _ in range(2000):
                cs, as_ = [rng.choice(C) for _ in C], [rng.choice(A) for _ in A]
                c_ = pooled(ans, cs, "wrong", items, pm)
                x0, x1 = pooled(ans, as_, "wrong", items, pm), pooled(pans, as_, "wrong", pad, pm)
                g0.append(c_ - x0); g1.append(c_ - x1); d.append(x1 - x0)
            q = lambda v: (100 * sorted(v)[50], 100 * sorted(v)[1949])   # noqa: E731
            out.append(f"gap, original passage:   {100 * (cw - aw):+.1f} points (95% interval {q(g0)[0]:+.1f} to {q(g0)[1]:+.1f})")
            out.append(f"gap, lengthened passage: {100 * (cw - pw):+.1f} points (95% interval {q(g1)[0]:+.1f} to {q(g1)[1]:+.1f})")
            out.append(f"wrong on absent, lengthened minus original: {100 * (pw - aw):+.1f} points (95% interval {q(d)[0]:+.1f} to {q(d)[1]:+.1f})")
            out.append(f"{'by domain':<14}{'n absent':>9}{'cat. wrong':>12}{'absent wrong':>14}{'lengthened':>12}{'gap, original':>15}{'gap, lengthened':>17}")
            for g in sorted({items[i]["graph"] for i in A}):
                Ag, Cg = [i for i in A if items[i]["graph"] == g], [i for i in C if items[i]["graph"] == g]
                cw, aw, pw = pooled(ans, Cg, "wrong", items, pm), pooled(ans, Ag, "wrong", items, pm), pooled(pans, Ag, "wrong", pad, pm)
                out.append(f"{g:<14}{len(Ag):>9}{100 * cw:>12.1f}{100 * aw:>14.1f}{100 * pw:>12.1f}{100 * (cw - aw):>15.1f}{100 * (cw - pw):>17.1f}")
            oth = [i for i in pad if pad[i]["state_1"] != "named" and i in items]
            if oth:
                aw, pw = pooled(ans, oth, "wrong", items, pm), pooled(pans, oth, "wrong", pad, pm)
                out.append(f"other first-hop states, {len(oth)} absent questions: wrong {100 * aw:.1f} with the original passage, {100 * pw:.1f} lengthened")
    else:
        out.append("skipped: give --pad-items and --pad-answers")
    out.append("")

    # ---- 2b. reverse control
    out.append("=== 2b. Reverse length control: category-level second passage cut to the length of an absent one (first hop entity-level)")
    if a.trim_items and a.trim_answers and os.path.exists(a.trim_items):
        tr = {}
        for l in open(a.trim_items, encoding="utf-8"):
            it = json.loads(l)
            tr[it["id"]] = it
        tans = load_answers(a.trim_answers, tr)
        tm = [m for m in models if m in tans]
        Ct = [i for i in tr if tr[i]["state_1"] == "named" and i in main_cmp]
        Aall = [i for i, it in main_cmp.items() if it["state_2"] == "silent"]
        if not tm or not Ct:
            out.append(f"no answers yet in {a.trim_answers}")
        else:
            def stats(src, ids, bank, ms):
                v = [outcome(bank[i], src[m][i]["pick"]) for m in ms for i in ids if i in src[m]]
                an = [x for x in v if x != "declined"]
                return (100 * len(an) / len(v), 100 * sum(x == "correct" for x in an) / max(1, len(an)), 100 * sum(x == "wrong" for x in v) / len(v)) if v else (float("nan"),) * 3
            l0 = sum(len(items[i]["passage_2"]) for i in Ct) / len(Ct)
            l1 = sum(len(tr[i]["passage_2"]) for i in Ct) / len(Ct)
            out.append(f"category-level questions cut: {len(Ct)} (second passage {l0:.0f} characters before, {l1:.0f} after)")
            out.append(f"{'passage':<34}{'answered':>10}{'precision':>11}{'wrong':>8}")
            o0, o1, oa = stats(ans, Ct, items, tm), stats(tans, Ct, tr, tm), stats(ans, Aall, items, tm)
            out.append(f"{'category-level, original':<34}{o0[0]:>10.1f}{o0[1]:>11.1f}{o0[2]:>8.1f}")
            out.append(f"{'category-level, cut short':<34}{o1[0]:>10.1f}{o1[1]:>11.1f}{o1[2]:>8.1f}")
            out.append(f"{'absent, original':<34}{oa[0]:>10.1f}{oa[1]:>11.1f}{oa[2]:>8.1f}")
            rng = random.Random(13)
            d0, d1 = [], []
            for _ in range(2000):
                cs, as_ = [rng.choice(Ct) for _ in Ct], [rng.choice(Aall) for _ in Aall]
                w = stats(ans, as_, items, tm)[2]
                d0.append(stats(ans, cs, items, tm)[2] - w); d1.append(stats(tans, cs, tr, tm)[2] - w)
            q = lambda v: (sorted(v)[50], sorted(v)[1949])   # noqa: E731
            out.append(f"wrong, category-level minus absent, original passages: {o0[2] - oa[2]:+.1f} points (95% interval {q(d0)[0]:+.1f} to {q(d0)[1]:+.1f})")
            out.append(f"wrong, category-level cut short minus absent:          {o1[2] - oa[2]:+.1f} points (95% interval {q(d1)[0]:+.1f} to {q(d1)[1]:+.1f})")
    else:
        out.append("skipped: give --trim-items and --trim-answers")
    out.append("")

    # ---- 3. forced choice
    out.append("=== 3. Forced choice: best of the five content options on every question (first hop entity-level)")
    sc = load_answers(a.scores, items) if a.scores else {}
    sc = {m: {i: r for i, r in d.items() if r.get("sc")} for m, d in sc.items()}
    sm = [m for m in models if sc.get(m)]

    def forced(r):
        return L[max(range(5), key=lambda k: r["sc"][k])]
    if not sm:
        out.append("skipped: no scores run found (--scores)")
    else:
        out.append(f"{'model':<38}" + "".join(f"{sn + ', forced':>24}{'precision if answered':>24}" for _, sn in ST))
        for m in sm + ["pooled"]:
            ms = sm if m == "pooled" else [m]
            line = f"{('all ' + str(len(sm)) + ', pooled') if m == 'pooled' else m[:37]:<38}"
            for s, _ in ST:
                ids = [i for i, it in main_cmp.items() if it["state_2"] == s]
                f = [forced(sc[x][i]) == items[i]["answer"] for x in ms for i in ids if i in sc[x]]
                o = [outcome(items[i], sc[x][i]["pick"]) for x in ms for i in ids if i in sc[x]]
                an = [v for v in o if v != "declined"]
                line += f"{pct(sum(f), len(f)):>24}{pct(sum(v == 'correct' for v in an), len(an)):>24}"
            out.append(line)
        scl = load_answers(a.scores, items, cond="closed")
        scl = {m: {i: r for i, r in d.items() if r.get("sc")} for m, d in scl.items()}
        if any(scl.get(m) for m in sm):
            line = f"{'no passage, forced (pooled)':<38}"
            for s, _ in ST:
                ids = [i for i, it in main_cmp.items() if it["state_2"] == s]
                f = [forced(scl[x][i]) == items[i]["answer"] for x in sm for i in ids if i in scl.get(x, {})]
                line += f"{pct(sum(f), len(f)):>24}{'':>24}"
            out.append(line)
        for s, sn in ST:
            ids = [i for i, it in main_cmp.items() if it["state_2"] == s]
            fn = lambda idl: (lambda f: sum(f) / len(f) if f else float("nan"))([forced(sc[x][i]) == items[i]["answer"] for x in sm for i in idl if i in sc[x]])  # noqa: E731
            lo, hi = boot(ids, fn)
            out.append(f"pooled forced choice, {sn}: {100 * fn(ids):.1f}% (95% interval {100 * lo:.1f} to {100 * hi:.1f}), n = {len(ids)}")
        if a.audit_key and os.path.exists(a.audit_key):
            key = [r for r in csv.DictReader(open(a.audit_key, encoding="utf-8-sig", newline="")) if r["item"] in items]
            out.append("on the human audit's questions (all models that have scores, pooled):")
            groups = [("entity-level", lambda r: r["label"] == "named"), ("category-level, both kinds", lambda r: r["label"].startswith("family")),
                      ("absent", lambda r: r["label"] == "silent"),
                      ("category-level second hop, first hop entity-level", lambda r: r["hop1_state"] == "named" and r["hop2_state"] == "family")]
            for name, pred in groups:
                ids = [r["item"] for r in key if pred(r)]
                f = [forced(sc[x][i]) == items[i]["answer"] for x in sm for i in ids if i in sc[x]]
                o = [outcome(items[i], sc[x][i]["pick"]) for x in sm for i in ids if i in sc[x]]
                an = [v for v in o if v != "declined"]
                fn = lambda idl: (lambda v: sum(v) / len(v) if v else float("nan"))([forced(sc[x][i]) == items[i]["answer"] for x in sm for i in idl if i in sc[x]])  # noqa: E731
                lo, hi = boot(ids, fn)
                fc = [forced(scl[x][i]) == items[i]["answer"] for x in sm for i in ids if i in scl.get(x, {})]
                out.append(f"  {name:<52}{len(ids):>4} questions: forced choice {pct(sum(f), len(f)).strip()}% (95% interval {100 * lo:.0f} to {100 * hi:.0f}); "
                           f"answered {pct(len(an), len(o)).strip()}%, precision when answering {pct(sum(v == 'correct' for v in an), len(an)).strip()}%"
                           + (f"; forced choice with no passage {pct(sum(fc), len(fc)).strip()}%" if fc else ""))
    out.append("")

    # ---- 4. decline baselines
    out.append("=== 4. Decline baselines (second hop, first hop entity-level; % of questions, nine models pooled)")
    out.append(f"{'rule':<52}{'entity answered':>17}{'correct':>9}{'wrong':>8}{'precision':>11}{'cat. wrong':>12}")

    def table(name, keep, src, ms):
        rows = []
        for m in ms:
            for i, it in main_cmp.items():
                if i in src[m]:
                    o = outcome(it, src[m][i]["pick"])
                    rows.append((it["state_2"], o if o == "declined" or keep(m, i, src[m][i]) else "declined"))
        if not rows:
            return
        en = [o for s, o in rows if s == "named"]
        an = [o for _, o in rows if o != "declined"]
        ca = [o for s, o in rows if s == "family"]
        out.append(f"{name:<52}{pct(sum(o != 'declined' for o in en), len(en)):>17}{pct(sum(o == 'correct' for _, o in rows), len(rows)):>9}"
                   f"{pct(sum(o == 'wrong' for _, o in rows), len(rows)):>8}{pct(sum(o == 'correct' for o in an), len(an)):>11}{pct(sum(o == 'wrong' for o in ca), len(ca)):>12}")
    table("none", lambda m, i, r: True, ans, models)
    table("string match: picked option named in passage 2", lambda m, i, r: named_in(items[i]["passage_2"], items[i]["options"][L.index(r["pick"])]), ans, models)
    table("string match: any option named in passage 2", lambda m, i, r: any(named_in(items[i]["passage_2"], o) for o in items[i]["options"][:5]), ans, models)
    table("the labels themselves", lambda m, i, r: items[i]["state_2"] == "named", ans, models)
    if sm:
        def conf(r):
            z = [math.exp(x) for x in r["sc"]]
            return z[L.index(r["pick"])] / sum(z)
        for cov in a.coverage:
            thr = {}
            for m in sm:                                  # per model: the threshold that answers this share of entity-level questions
                cs = sorted((conf(sc[m][i]) for i, it in main_cmp.items() if it["state_2"] == "named" and i in sc[m]
                             and sc[m][i]["pick"] != it["nei"]), reverse=True)
                n_ent = sum(1 for i, it in main_cmp.items() if it["state_2"] == "named" and i in sc[m])
                k = min(len(cs), max(1, round(cov / 100 * n_ent)))
                thr[m] = cs[k - 1] if cs else 1.0
            table(f"confidence threshold, entity answered about {cov:g}%", lambda m, i, r: conf(r) >= thr[m], sc, sm)
    else:
        out.append("confidence threshold: skipped, needs the scores run (--scores) and --coverage")
    out.append("string match needs no training. The confidence threshold is set per model on the entity-level questions; "
               "where a model answers fewer entity-level questions than the target, it keeps all of its answers.")
    out.append("")
    out.append("=== 5. The headline drop with questions and with bridges resampled (models pooled)")

    def drop(idl):
        def prec(state):
            v = [outcome(items[i], ans[m][i]["pick"]) for m in models for i in idl if items[i]["state_2"] == state and i in ans[m]]
            an = [x for x in v if x != "declined"]
            return sum(x == "correct" for x in an) / len(an) if an else float("nan")
        return 100 * (prec("named") - prec("family"))
    ids = [i for i, it in main_cmp.items() if it["state_2"] in ("named", "family")]
    lo, hi = boot(ids, drop)
    by_b = defaultdict(list)
    for i in ids:
        by_b[(items[i]["graph"], items[i]["b"])].append(i)
    keys = list(by_b)
    rng = random.Random(17)
    vals = sorted(v for v in (drop([i for k in (rng.choice(keys) for _ in keys) for i in by_b[k]]) for _ in range(2000)) if v == v)
    out.append(f"drop, entity-level minus category-level precision: {drop(ids):.1f} points; {len(ids)} questions on {len(keys)} bridges")
    out.append(f"  95% interval, questions resampled: {lo:.1f} to {hi:.1f}")
    out.append(f"  95% interval, bridges resampled:   {vals[50]:.1f} to {vals[1949]:.1f}")
    text = "\n".join(out)
    print(text)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
