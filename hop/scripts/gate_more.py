#!/usr/bin/env python3
"""Detect, then decline, on answers already on disk: frontier models, large open models and search agents.

    python3 gate_more.py --items 'eval4/option_check/items_clean/*.jsonl' --test detect/eval.jsonl --pred detect/pred \\
        --answers open=eval4/answers frontier=eval4/api_batch/answers large=eval4/answers_big --agents eval4/agent \\
        --out detect/gate_more.txt

Rule, as in detect_gate.py: a model's answer is kept only when the detector says the second-hop passage names a
candidate; otherwise the system declines. Main questions with an entity-level first hop. For the main test the answers
are those given with both passages. For agents the answer is the agent's final action, and the detector reads the
benchmark's second-hop passage for the same question. Detectors: the encoder and the fine-tuned LLM trained on the part
of Large that shares no bridge with Eval (seeds averaged), and the labels themselves. Nothing is run again.
Per model and per group: wrong answers (% of questions) before and after, the share removed, wrong answers on
category-level questions, correct answers, and the share of entity-level questions still answered.
Standard library only.
"""
import argparse
import glob
import json
import os
from collections import defaultdict


def pct(x):
    return "   --" if x != x else f"{100 * x:5.1f}"


def rate(rows, what, state=None):
    rs = [o for s, o in rows if state is None or s == state]
    return sum(o == what for o in rs) / len(rs) if rs else float("nan")


def answered(rows, state):
    rs = [o for s, o in rows if s == state]
    return sum(o != "declined" for o in rs) / len(rs) if rs else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--answers", nargs="*", default=[], help="group=folder of multiple-choice answers")
    ap.add_argument("--agents", default="")
    ap.add_argument("--detectors", nargs="*", default=["trained:disjoint", "trained[qwen7b-lora]:disjoint"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = {}
    for p in sorted({f for x in a.items for f in glob.glob(x)}):
        for l in open(p, encoding="utf-8"):
            if l.strip():
                it = json.loads(l)
                if it.get("kind") != "hop1" and it["state_1"] == "named":
                    items[it["id"]] = it
    ex = {r["item"]: r for r in map(json.loads, open(a.test, encoding="utf-8")) if r["item"] in items}
    runs = defaultdict(dict)
    for p in sorted(glob.glob(os.path.join(a.pred, "*.jsonl"))):
        for l in open(p, encoding="utf-8"):
            d = json.loads(l)
            if d["detector"] in a.detectors:
                runs[d["detector"]].setdefault(d.get("seed", 0), {})[d["id"]] = d["pred"]
    missing = [d for d in a.detectors if d not in runs]
    if missing:
        have = sorted({json.loads(open(p, encoding="utf-8").readline())["detector"] for p in glob.glob(os.path.join(a.pred, "*.jsonl"))})
        raise SystemExit(f"no predictions for {missing}. Detectors on disk: {have}")
    groups = []                                           # (group, {model: {item: outcome}})
    for spec in a.answers:
        g, d = spec.split("=", 1)
        ans = defaultdict(dict)
        for p in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
            for l in open(p, encoding="utf-8"):
                try:
                    r = json.loads(l)
                except ValueError:
                    continue
                it = items.get(r["id"])
                if not it or r["cond"] != "p12" or not r.get("pick") or r.get("status", "completed") != "completed":
                    continue
                ans[r["model"]].setdefault(r["id"], "correct" if r["pick"] == it["answer"] else "declined" if r["pick"] == it["nei"] else "wrong")
        if ans:
            groups.append((g, ans))
        else:
            print(f"note: no answers with both passages in {d}")
    if a.agents:
        ans = defaultdict(dict)
        for p in sorted(glob.glob(os.path.join(a.agents, "*.jsonl"))):
            for l in open(p, encoding="utf-8"):
                try:
                    r = json.loads(l)
                except ValueError:
                    continue
                it = items.get(r["id"])
                if not it:
                    continue
                o = "declined" if r.get("final") != "answer" or r.get("pick") == it["nei"] else "correct" if r.get("pick") == it["answer"] else "wrong"
                ans[r["model"]].setdefault(r["id"], o)
        if ans:
            groups.append(("agents", ans))
    if not groups:
        raise SystemExit("no answers found")
    names = {"trained:disjoint": "encoder", "trained[qwen7b-lora]:disjoint": "LLM"}
    dets = [(names.get(d, d), list(runs[d].values())) for d in a.detectors] + [("labels", None)]

    def gate(am, pr):
        rs = []
        for i, o in am.items():
            e = ex.get(i)
            if not e:
                continue
            p = "named" if pr == "none" else e["label"] if pr is None else pr.get(e["id"])
            if p is None:
                continue
            rs.append((items[i]["state_2"], o if p == "named" else "declined"))
        return rs

    def line(name, sets):
        """sets: list of answer maps (one per model; more than one for a pooled row)."""
        base = [x for am in sets for x in gate(am, "none")]
        if not base:
            return None
        base_w = rate(base, "wrong")
        s = f"{name[:34]:<35}{len(base):>6}{pct(base_w):>7}"
        for _dn, seeds in dets:
            vs = [[x for am in sets for x in gate(am, pr)] for pr in (seeds if seeds is not None else [None])]
            w = sum(rate(v, "wrong") for v in vs) / len(vs)
            s += f"{pct(w):>9}{(f'{100 * (1 - w / base_w):.0f}%' if base_w else '--'):>6}"
        s += f"  |{pct(rate(base, 'wrong', 'family')):>6}"
        for _dn, seeds in dets:
            vs = [[x for am in sets for x in gate(am, pr)] for pr in (seeds if seeds is not None else [None])]
            s += f"{pct(sum(rate(v, 'wrong', 'family') for v in vs) / len(vs)):>9}"
        s += f"  |{pct(rate(base, 'correct')):>6}"
        v0 = [[x for am in sets for x in gate(am, pr)] for pr in dets[0][1]]
        s += f"{pct(sum(rate(v, 'correct') for v in v0) / len(v0)):>9}"
        s += f"  |{pct(answered(base, 'named')):>6}{pct(sum(answered(v, 'named') for v in v0) / len(v0)):>9}"
        return s

    out = ["Detect, then decline, on the second hop (main questions, first hop entity-level; % of questions).",
           "An answer is kept only when the detector says the second-hop passage names a candidate.", ""]
    head = f"{'model':<35}{'n':>6}{'wrong':>7}" + "".join(f"{dn:>9}{'cut':>6}" for dn, _ in dets) + \
           f"  |{'cat.':>6}" + "".join(f"{dn:>9}" for dn, _ in dets) + f"  |{'right':>6}{dets[0][0]:>9}  |{'ent.':>6}{dets[0][0]:>9}"
    for g, ans in groups:
        out.append(f"=== {g}")
        out.append(head)
        for m in sorted(ans):
            l = line(m, [ans[m]])
            if l:
                out.append(l)
        if len(ans) > 1:
            out.append(line(f"all {len(ans)}, pooled", list(ans.values())))
        out.append("")
    out.append("wrong: wrong answers with no detector, then with each detector and the share of wrong answers removed. cat.: wrong "
               "answers on category-level questions, before and with each detector. right: correct answers, before and with the first "
               "detector. ent.: entity-level questions answered, before and with the first detector. labels: the pipeline's labels "
               "used as the detector. For agents the detector reads the benchmark's second-hop passage, not the agent's search results.")
    text = "\n".join(out)
    print(text)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
