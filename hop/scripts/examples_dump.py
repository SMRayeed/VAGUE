#!/usr/bin/env python3
"""Worked examples for slides: real questions, the exact prompt of every configuration, and every model's answer.

    python3 scripts/examples_dump.py --root ${VAGUE_SCRATCH}/ara_ext --out examples.json

Reads (nothing is run, no GPU, a few seconds):
    eval4/items_*.jsonl            the evaluation set
    eval4/answers/*.jsonl          the nine models' answers, every condition (multiple choice and open-ended)
    eval4/judged_answers/*.jsonl   the judge's verdicts on the open-ended answers
    eval4/answers_reason/*.jsonl   Qwen3 8B and 32B, thinking on and off (final reply only)
    detect/eval.jsonl, detect/pred the detectors' inputs and predictions
Picks, per domain:
    - the questions whose bridge is named with --bridge (default: Barbra Streisand, William Dieterle, Akon)
    - category-level questions (first hop entity, second hop category) that have every condition, where most models
      answer with both passages and many are wrong: the running examples
    - entity-level and absent questions of the same chain types: the comparisons
    - first-hop questions with an entity-level and a category-level first passage
For each picked question: the item, the exact prompt of every condition (pilot_eval.prompt), every model's answer,
the judge's verdicts, the reasoning models' answers, and the detectors' inputs and predictions for both hops.
Standard library only.
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_eval import conditions_for, prompt  # noqa: E402

LET = "ABCDEF"


def rows(pattern):
    for p in sorted(glob.glob(pattern)):
        for l in open(p, encoding="utf-8"):
            l = l.strip()
            if l:
                yield json.loads(l)


def outcome(it, pick):
    if not pick or pick not in LET[:len(it["options"])]:
        return ""
    return "correct" if pick == it["answer"] else ("declined" if pick == it["nei"] else "wrong")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="the ext root, e.g. ${VAGUE_SCRATCH}/ara_ext")
    ap.add_argument("--eval", default="eval4")
    ap.add_argument("--out", default="examples.json")
    ap.add_argument("--bridge", nargs="*", default=["Barbra Streisand", "William Dieterle", "Akon"])
    ap.add_argument("--per-domain", type=int, default=4)
    a = ap.parse_args()
    ev = os.path.join(a.root, a.eval)
    items = {it["id"]: it for it in rows(os.path.join(ev, "items_*.jsonl"))}
    if not items:
        raise SystemExit(f"no items in {ev}")
    ans = defaultdict(lambda: defaultdict(dict))            # id -> cond -> model -> record
    for r in rows(os.path.join(ev, "answers", "*.jsonl")):
        if r["id"] in items:
            it = items[r["id"]]
            ans[r["id"]][r["cond"]][r["model"]] = {"pick": r.get("pick", ""), "reply": r.get("reply", ""),
                                                   "outcome": outcome(it, r.get("pick", ""))}
    for r in rows(os.path.join(ev, "judged_answers", "*.jsonl")):
        if r["id"] in items:
            m = r.get("model") or r.get("answer_model") or ""
            for mod, rec in ans[r["id"]].get(r["cond"], {}).items():       # match the judged reply to its model
                if (not m or m == mod) and rec.get("reply") == r.get("reply"):
                    rec["verdict"] = r.get("verdict", "")
    reason = defaultdict(lambda: defaultdict(dict))
    for p in sorted(glob.glob(os.path.join(ev, "answers_reason", "*.jsonl"))):
        tag = os.path.basename(p)[:-6]
        for r in rows(p):
            if r["id"] in items:
                it = items[r["id"]]
                reason[r["id"]][r["cond"]][r.get("model", tag) + (f" [{tag}]" if r.get("model") and r["model"] != tag else "")] = {
                    "pick": r.get("pick", ""), "reply": r.get("reply", ""), "outcome": outcome(it, r.get("pick", "")),
                    "think_tokens": r.get("think_tokens", 0), "truncated": r.get("truncated", False)}
    det_in, det = {}, defaultdict(dict)
    dpath = os.path.join(a.root, "detect", "eval.jsonl")
    if os.path.exists(dpath):
        for r in rows(dpath):
            det_in[r["id"]] = {k: r.get(k) for k in ("item", "hop", "label", "hop_question", "candidates", "passage")}
        for p in sorted(glob.glob(os.path.join(a.root, "detect", "pred", "*.jsonl"))):
            for r in rows(p):
                if r["id"] in det_in and r.get("seed", 0) == 0:
                    det[r["id"]][r["detector"]] = r["pred"]

    def n_mc(i, cond, kind):
        return sum(1 for x in ans[i].get(cond, {}).values() if x["outcome"] == kind)

    def coverage(it):                                     # conditions answered, out of the conditions the question has
        return sum(1 for c in conditions_for(it) if ans[it["id"]].get(c))

    def core(it):
        return bool(ans[it["id"]].get("p12"))

    main_items = [it for it in items.values() if it.get("kind") != "hop1"]
    hop1 = [it for it in items.values() if it.get("kind") == "hop1"]
    pick, why = [], {}

    def add(it, reason_):
        if it["id"] not in why:
            pick.append(it["id"])
            why[it["id"]] = reason_

    for it in main_items:
        if it["b"] in a.bridge:
            add(it, f"bridge named on the command line ({it['b']})")
    for g in sorted({it["graph"] for it in main_items}):
        dom = [it for it in main_items if it["graph"] == g and it["state_1"] == "named"]
        ec = [it for it in dom if it["state_2"] == "family" and core(it)]
        ec.sort(key=lambda it: (-coverage(it), -n_mc(it["id"], "p12", "wrong"), n_mc(it["id"], "p12", "declined"), it["id"]))
        for it in ec[:a.per_domain]:
            add(it, f"{g}: E/C running example; with both passages {n_mc(it['id'], 'p12', 'wrong')} models wrong, "
                    f"{n_mc(it['id'], 'p12', 'correct')} right, {n_mc(it['id'], 'p12', 'declined')} declined")
        pairs = {it["pair"] for it in ec[:a.per_domain]}
        ee = [it for it in dom if it["state_2"] == "named" and it["pair"] in pairs and core(it)]
        ee.sort(key=lambda it: (-coverage(it), -n_mc(it["id"], "p12", "correct"), it["id"]))
        for it in ee[:2]:
            add(it, f"{g}: E/E comparison; {n_mc(it['id'], 'p12', 'correct')} models right with both passages")
        ea = [it for it in dom if it["state_2"] == "silent" and it["pair"] in pairs and core(it)]
        ea.sort(key=lambda it: (-coverage(it), -n_mc(it["id"], "p12", "declined"), it["id"]))
        for it in ea[:2]:
            add(it, f"{g}: E/A comparison; {n_mc(it['id'], 'p12', 'declined')} models declined with both passages")
        for st in ("named", "family"):
            h = [it for it in hop1 if it["graph"] == g and it["state_1"] == st and ans[it["id"]].get("pool")]
            h.sort(key=lambda it: (-(n_mc(it["id"], "pool", "correct") if st == "named" else n_mc(it["id"], "pool", "wrong")), it["id"]))
            for it in h[:1]:
                add(it, f"{g}: first-hop question, first passage {st}")

    out = []
    for i in pick:
        it = dict(items[i])
        for k in ("valid_answers", "candidates_1", "candidates_2", "open_correct", "open_family"):
            if isinstance(it.get(k), list) and len(it[k]) > 12:
                it[k] = it[k][:12] + [f"... {len(items[i][k]) - 12} more"]
        conds = conditions_for(items[i])
        out.append({"why": why[i], "item": it, "coverage": f"{coverage(items[i])} of {len(conds)} conditions answered",
                    "prompts": {c: prompt(items[i], c) for c in conds},
                    "answers": {c: ans[i].get(c, {}) for c in conds},
                    "reason": reason.get(i, {}),
                    "detect": {d: {"input": det_in[d], "pred": det.get(d, {})} for d in (f"{i}|h1", f"{i}|h2") if d in det_in}})
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{len(out)} questions written to {a.out} ({os.path.getsize(a.out) // 1024} KB)")
    for r in out:
        print(f"  {r['item']['id']:<28} {r['item']['graph']:<9} {r['item']['state_1']}/{r['item']['state_2']}  {r['why']}")


if __name__ == "__main__":
    main()
