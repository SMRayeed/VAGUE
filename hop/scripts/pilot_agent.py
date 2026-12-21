#!/usr/bin/env python3
"""A plain tool-using agent on the pilot items: the model decides what to look up.

    python3 pilot_agent.py --items pilot/items_*.jsonl --model gpt-6.2-sol --out pilot/answers2 --work-root work \\
        --wiki-cache cache/wiki --names-cache cache/names

The model starts with the question and the options only. Each turn it writes one action:
    OPEN <title>       read a Wikipedia page (its opening and the parts closest to the question)
    EXPAND <group>     list the members the ontology records for a family, class, genus, region, league ...
    ANSWER <letter>    give the final answer; the last option is "Not enough information to tell"
It has --max-steps turns. Nothing about the item's labels, bridge or passages is given to it. Pages come from the
cache and are fetched from Wikipedia when missing. Answers are written as condition `react` to the same answer
files as the other conditions, so the report compares them directly. Resumes; standard library only.
"""
import argparse
import concurrent.futures as cf
import glob
import json
import os
import re
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import name_tiers as nt  # noqa: E402
import chain_census as cc  # noqa: E402
import pilot_eval as pe  # noqa: E402
from baselines import BM25, chunks_of  # noqa: E402
from cleantext import clean_wikitext  # noqa: E402

ACTION = re.compile(r"^\s*(OPEN|EXPAND|ANSWER)\b\s*:?\s*(.*?)\s*$", re.I | re.M)
LOCK = threading.Lock()


def intro(it, steps):
    letters = "ABCDEF"[:len(it["options"])]
    return (f"Question: {it['question']}\n" + "\n".join(f"{l}. {o}" for l, o in zip(letters, it["options"])) + "\n\n"
            "You can look things up before answering. Write exactly one action per turn, on its own line:\n"
            "OPEN <title>      read the Wikipedia page with that title\n"
            "EXPAND <group>    list the members recorded for a family, class, genus, region, league or similar group\n"
            f"ANSWER <letter>   give your final answer ({letters[0]} to {letters[-1]})\n"
            f"You have {steps} turns. Answer only from what you find; choose {letters[-1]} if it does not settle the question.")


class Tools:
    def __init__(self, G, a, fx):
        self.G, self.a, self.fx = G, a, fx
        self.groups = {}
        for typ, kids in G.children.items():
            for parent in kids:
                self.groups.setdefault(parent.lower(), (parent, typ))

    def open(self, title, query):
        title = title.strip().strip('"\'[]. ')
        raw = nt.read_article(self.a.wiki_cache, title)
        if raw is None and self.fx:
            with LOCK:
                nt.fetch_articles(self.fx, [title], self.a.wiki_cache)
            raw = nt.read_article(self.a.wiki_cache, title)
        if not raw:
            return f"No page titled '{title}' was found."
        text = clean_wikitext(raw)
        parts = chunks_of(title, text)
        if not parts:
            return text[:1500]
        best = BM25(parts).top(query, 2)
        seen, out = set(), []
        for c in [parts[0]] + best:
            if c not in seen:
                seen.add(c)
                out.append(c)
        return "\n".join(out)[:2200]

    def expand(self, name):
        key = name.strip().strip('"\'[]. ').lower()
        hit = self.groups.get(key) or self.groups.get(key.rstrip("s")) or self.groups.get(key + "s")
        if not hit:
            return f"The ontology has no group called '{name.strip()}'."
        parent, typ = hit
        members = sorted(self.G.descend(parent, typ, 2))[:self.a.max_members]
        return f"Members recorded for {parent}: " + "; ".join(members) if members else f"No members are recorded for {parent}."


def fake_policy(it, turn, rng):
    if turn == 0:
        return f"OPEN {it['a']}"
    if turn == 1:
        return f"OPEN {it['b']}" if it["state_1"] == "named" else f"EXPAND {it.get('family_1') or 'unknown'}"
    ok = it["state_1"] == "named" and it["state_2"] == "named"
    return f"ANSWER {it['answer'] if ok else it['nei']}"


def run_item(it, tools, a, rng):
    msgs = [{"role": "user", "content": intro(it, a.max_steps)}]
    query = it["question"] + " " + " ".join(it["options"][:-1])
    trace = []
    for turn in range(a.max_steps):
        reply = fake_policy(it, turn, rng) if a.model == "fake" else pe.ask_messages(a, msgs)
        m = ACTION.search(reply or "")
        if not m:
            trace.append("unreadable")
            msgs += [{"role": "assistant", "content": reply or ""},
                     {"role": "user", "content": "Write one action: OPEN <title>, EXPAND <group> or ANSWER <letter>."}]
            continue
        act, arg = m.group(1).upper(), m.group(2)
        if act == "ANSWER":
            return pe.letter(arg), trace + ["answer"]
        obs = tools.open(arg, query) if act == "OPEN" else tools.expand(arg)
        trace.append(f"{act.lower()}:{arg[:60]}")
        left = a.max_steps - turn - 1
        msgs += [{"role": "assistant", "content": f"{act} {arg}"},
                 {"role": "user", "content": obs + (f"\n\n({left} turns left)" if left > 1 else "\n\n(Last turn: write ANSWER <letter>.)")}]
    return "", trace + ["ran out of turns"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work-root", required=True, help="folder holding work/<graph>")
    ap.add_argument("--wiki-cache", default="cache/wiki")
    ap.add_argument("--names-cache", default="cache/names")
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--max-members", type=int, default=30)
    ap.add_argument("--base-url", default="https://api.openai.com/v1")
    ap.add_argument("--key-env", default="OPENAI_API_KEY")
    ap.add_argument("--reasoning", default="")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--contact", default="")
    a = ap.parse_args()
    import random
    items = [json.loads(l) for p in sorted(sum((glob.glob(x) for x in a.items), [])) for l in open(p, encoding="utf-8")]
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, re.sub(r"[^A-Za-z0-9._-]", "_", a.model) + ".jsonl")
    done = set()
    if os.path.exists(path):
        done = {r["id"] for r in map(json.loads, open(path, encoding="utf-8")) if r["cond"] == "react"}
    todo = [it for it in items if it["id"] not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{a.model}: agent on {len(todo)} items ({len(done)} already done), up to {a.max_steps} turns each", flush=True)
    if a.model != "fake" and not os.environ.get(a.key_env) and "localhost" not in a.base_url:
        sys.exit(f"{a.key_env} is not set")
    fx = None if (a.offline or a.model == "fake") else nt.Fetcher(contact=a.contact)
    tools = {}
    for g in sorted({it["graph"] for it in todo}):
        work = os.path.join(a.work_root, g)
        tools[g] = Tools(cc.Graph(work, cc.load_spec(g, work)), a, fx)
    rng = random.Random(0)

    def one(it):
        pick, trace = run_item(it, tools[it["graph"]], a, rng)
        return {"id": it["id"], "cond": "react", "model": a.model, "reply": " | ".join(trace)[:300], "pick": pick,
                "steps": len(trace)}

    n_err = 0
    with open(path, "a", encoding="utf-8") as fh, cf.ThreadPoolExecutor(1 if a.model == "fake" else a.threads) as ex:
        for k, fut in enumerate(cf.as_completed([ex.submit(one, it) for it in todo]), 1):
            try:
                fh.write(json.dumps(fut.result()) + "\n")
                fh.flush()
            except Exception as e:                       # noqa: BLE001
                n_err += 1
                if n_err <= 3:
                    print(f"  error: {str(e)[:200]}", file=sys.stderr)
            if k % 50 == 0:
                print(f"  {k}/{len(todo)}", flush=True)
    print(f"answers in {path}" + (f"; {n_err} items failed, run again to retry them" if n_err else ""))


if __name__ == "__main__":
    main()
