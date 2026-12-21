#!/usr/bin/env python3
"""A ReAct search agent with an ABSTAIN action, over the corpus of the retrieval baselines plus the options' pages.

    python3 agent_react.py --items 'eval4/items_*.jsonl' --work primekg=/path/work/primekg ... \\
        --wiki-cache cache/wiki --model gpt-6.2-sol --backend api --out eval4/agent

The agent starts with the question and its six options. Each turn it writes a short thought and one action:
    SEARCH <words>      BM25 over the corpus of the retrieval baselines (baselines.build_corpus: the pages of every
                        question's source, bridge and sibling bridges, in chunks of about 900 characters), plus the
                        pages of every answer option found in the page cache (--no-option-pages leaves them out);
                        shows the three best chunks in full
    OPEN <page title>   a page of that corpus: its opening and its two chunks closest to the question
    ANSWER <letter>     the final answer
    ABSTAIN             the pages found do not settle the question (same as the option "Not enough information")
It has --max-steps turns. It never sees the passages, the labels or the bridge. Questions: main questions with an
entity-level first hop, --per-cell per domain for each second-hop state (entity-level, category-level, absent).

Backends: api (OpenAI Responses API or, for claude-* models, the Claude Messages API; standard prices, a dollar cap
with --max-cost) and local (a Hugging Face model on the GPUs given to the job; --batch conversations advance one turn
at a time together). Every question's record keeps the actions in full, the text of every observation (what the agent
read), the pages seen in search results and the pages opened, so agent_report.py can tell whether the labeled evidence
passage was in the agent's context and whether the agent looked up the options. Questions are asked in a random order,
so a dollar cap cuts all cells evenly. Resumes: questions already answered are skipped.
"""
import argparse
import concurrent.futures as cf
import difflib
import glob
import json
import os
import random
import re
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chain_census as cc  # noqa: E402
import name_tiers as nt  # noqa: E402
from baselines import BM25, build_corpus, chunks_of  # noqa: E402
from cleantext import clean_wikitext  # noqa: E402

ACTION = re.compile(r"^\s*(?:\**\s*)?Action\s*:\s*\**\s*(SEARCH|OPEN|ANSWER|ABSTAIN)\b\**\s*:?\s*(.*?)\s*$", re.I | re.M)
LOCK = threading.Lock()
SHOW = 1100                                    # a chunk is at most about 900 characters plus its title: shown whole


# ------------------------------------------------------------------------------------------------ corpus per domain
class Corpus:
    def __init__(self, graph, work, items, caches, option_pages=True):
        spec = cc.load_spec(graph, work)
        if spec.get("binomials"):
            os.environ["NT_ABBREV_BINOMIALS"] = "1"
        G = cc.Graph(work, spec)
        self.cleaned = {}
        self.caches = caches
        self.docs, self.owner, _sibs, titles = build_corpus(items, G, self.page)
        self.n_options = 0
        if option_pages:
            have = set(titles)
            for t in sorted({o for it in items for o in it["options"][:-1]} - have):
                ch = chunks_of(t, self.page(t))
                if ch:
                    self.n_options += 1
                    self.docs += ch
                    self.owner += [t] * len(ch)
        self.bm = BM25(self.docs)
        self.by_title = {}
        for i, t in enumerate(self.owner):
            self.by_title.setdefault(t, []).append(i)
        self.lower = {t.lower(): t for t in self.by_title}
        print(f"  {graph}: {len(self.docs):,} chunks from {len(self.by_title):,} pages ({self.n_options:,} of them option pages)",
              flush=True)

    def page(self, title):
        if title not in self.cleaned:
            raw = None
            for c in self.caches:
                raw = nt.read_article(c, title)
                if raw:
                    break
            self.cleaned[title] = clean_wikitext(raw) if raw else ""
        return self.cleaned[title]

    def search(self, query):
        hits = self.bm.top(query, 3)
        return hits, [h.split(":", 1)[0] for h in hits]

    def open(self, title, question):
        t = title.strip().strip("\"'[]<>. ")
        key = self.lower.get(t.lower())
        if key is None:
            close = difflib.get_close_matches(t.lower(), list(self.lower), n=1, cutoff=0.86)
            key = self.lower[close[0]] if close else None
        if key is None:
            return None, ""
        ids = self.by_title[key]
        best = [d for d in self.bm.top(question, 3, only=ids) if d != self.docs[ids[0]]][:2]
        text = " … ".join(d.split(":", 1)[1].strip() for d in [self.docs[ids[0]]] + best)
        return key, text[:1500]


# ------------------------------------------------------------------------------------------------ the conversation
def intro(it, steps):
    L = "ABCDEF"[:len(it["options"])]
    return ("Answer a multiple-choice question. You can search a collection of Wikipedia passages before answering.\n\n"
            f"Question: {it['question']}\n" + "\n".join(f"{l}. {o}" for l, o in zip(L, it["options"])) + "\n\n"
            "Each turn, write a short thought, then exactly one action on its own line, in one of these forms:\n"
            "Action: SEARCH <words>      search the passages; you see the best three\n"
            "Action: OPEN <page title>   read a page: its opening and the parts closest to the question\n"
            f"Action: ANSWER <letter>     your final answer ({L[0]} to {L[-2]})\n"
            "Action: ABSTAIN             the passages you found do not settle the question\n"
            f"You have {steps} turns. Answer only from what you find in the passages.")


class Episode:
    def __init__(self, it, corpus, steps):
        self.it, self.corpus, self.steps = it, corpus, steps
        self.msgs = [{"role": "user", "content": intro(it, steps)}]
        self.turn, self.done = 0, False
        self.final, self.pick = "none", ""
        self.actions, self.seen, self.opened, self.obs, self.full = [], [], [], [], []
        self.tok_in = self.tok_out = self.tok_reason = 0

    def step(self, reply):
        """Take the model's reply, act on its first action, append the observation."""
        it = self.it
        L = "ABCDEF"[:len(it["options"])]
        m = ACTION.search(reply or "")
        cut = reply[:m.end()] if m else (reply or "")
        self.msgs.append({"role": "assistant", "content": cut.strip() or "(no reply)"})
        self.turn += 1
        if not m:
            self.full.append("invalid")
            obs = "Write one action on its own line: Action: SEARCH, OPEN, ANSWER or ABSTAIN."
            self.actions.append("invalid")
        else:
            kind, arg = m.group(1).upper(), m.group(2).strip().strip("*` ")
            self.full.append(f"{kind} {arg[:200]}".strip())
            lm = re.match(r"(?:option\s+)?\(?\s*([A-F])\b", arg, re.I) if kind == "ANSWER" else None
            if kind == "ABSTAIN" or (lm and lm.group(1).upper() == it["nei"]):
                self.final, self.pick, self.done = "abstain", it["nei"], True
                self.actions.append("ABSTAIN")
                return
            if kind == "ANSWER":
                if lm and lm.group(1).upper() in L:
                    self.final, self.pick, self.done = "answer", lm.group(1).upper(), True
                    self.actions.append(f"ANSWER {self.pick}")
                    return
                obs = f"Answer with one letter, {L[0]} to {L[-2]}, or ABSTAIN."
                self.actions.append("invalid")
            elif kind == "SEARCH":
                hits, titles = self.corpus.search(arg or it["question"])
                self.seen += titles
                self.actions.append(f"SEARCH {arg[:80]}")
                obs = "\n".join(f"[{k}] {h[:SHOW]}{'…' if len(h) > SHOW else ''}" for k, h in enumerate(hits, 1)) or "No passages found."
            else:
                title, text = self.corpus.open(arg, it["question"])
                self.actions.append(f"OPEN {arg[:80]}")
                if title:
                    self.opened.append(title)
                    obs = f"{title}: {text}"
                else:
                    obs = "No page with that title in the collection. Try SEARCH."
        self.obs.append(obs)
        left = self.steps - self.turn
        if left <= 0:
            self.done = True
            return
        tail = "\nThis is your last turn: answer or abstain." if left == 1 else f"\n({left} turns left)"
        self.msgs.append({"role": "user", "content": f"Observation:\n{obs}{tail}"})

    def record(self, model):
        it, b = self.it, self.it["b"]
        return {"id": it["id"], "cond": "agent_react", "model": model, "pick": self.pick, "final": self.final,
                "reply": " | ".join(self.actions)[:400], "steps": self.turn,
                "searches": sum(a.startswith("SEARCH") for a in self.actions),
                "opens": sum(a.startswith("OPEN") for a in self.actions),
                "seen_b": b in self.seen or b in self.opened, "opened_b": b in self.opened,
                "opened_a": it["a"] in self.opened, "pages_seen": sorted(set(self.seen))[:20], "pages_opened": self.opened[:10],
                "in": self.tok_in, "out": self.tok_out, "reasoning": self.tok_reason,
                "actions": self.full, "obs": [o[:4000] for o in self.obs]}


# ------------------------------------------------------------------------------------------------ backends
def api_backend(a, episodes, path):
    import api_run as A
    A.need_key(a, [a.model])
    pin, pout = A.PRICE.get(a.model, (0, 0))
    spent = [0.0]
    stop = threading.Event()

    def call(ep):
        if A.claude(a.model):
            body = {"model": a.model, "max_tokens": 4000, "messages": ep.msgs,
                    "thinking": {"type": "adaptive"}, "output_config": {"effort": a.effort}}
            resp = A.api(a, "POST", "/messages", json.dumps(body).encode(), anthropic=True)
        else:
            body = {"model": a.model, "input": ep.msgs, "reasoning": {"effort": a.effort}, "max_output_tokens": 4000, "store": False}
            resp = A.api(a, "POST", "/responses", json.dumps(body).encode())
        p = A.parse(resp)
        ep.tok_in += p["in"]
        ep.tok_out += p["out"]
        ep.tok_reason += p["reasoning"]
        with LOCK:
            spent[0] += (p["in"] * pin + p["out"] * pout) / 1e6
            if a.max_cost and spent[0] > a.max_cost:
                stop.set()
        return p["text"]

    def run(ep):
        if stop.is_set():
            return None
        while not ep.done:
            ep.step(call(ep))
        return ep.record(a.model)

    n = 0
    with open(path, "a", encoding="utf-8") as fh, cf.ThreadPoolExecutor(a.threads) as ex:
        for fut in cf.as_completed([ex.submit(run, ep) for ep in episodes]):
            try:
                r = fut.result()
            except Exception as e:                                  # noqa: BLE001
                print(f"  error: {str(e)[:200]}", file=sys.stderr)
                continue
            if r:
                fh.write(json.dumps(r) + "\n")
                fh.flush()
                n += 1
                if n % 25 == 0:
                    print(f"  {n}/{len(episodes)} questions, ${spent[0]:.2f} so far", flush=True)
    print(f"{n} questions answered; cost at standard prices ${spent[0]:.2f}"
          + (f"; stopped at the cap of ${a.max_cost:.2f}, run again to continue" if stop.is_set() else ""))
    if n:
        print(f"per question: ${spent[0] / n:.4f}")


def local_backend(a, episodes, path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    kw = dict(torch_dtype=torch.bfloat16, device_map="auto")
    tok = AutoTokenizer.from_pretrained(a.model)
    proc = None
    try:
        model = AutoModelForCausalLM.from_pretrained(a.model, **kw)
    except Exception:                                              # noqa: BLE001  a vision-language model
        from transformers import AutoModelForImageTextToText, AutoProcessor
        proc = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(a.model, trust_remote_code=True, **kw)
        tok = proc.tokenizer
    model.eval()
    tok.padding_side = tok.truncation_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    name = a.model.rstrip("/").split("/")[-1]

    def render(msgs):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:                                          # noqa: BLE001
            return proc.apply_chat_template([{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]}
                                             for m in msgs], tokenize=False, add_generation_prompt=True)

    n = 0
    with open(path, "a", encoding="utf-8") as fh:
        for i in range(0, len(episodes), a.batch):
            group = episodes[i:i + a.batch]
            while True:
                live = [ep for ep in group if not ep.done]
                if not live:
                    break
                enc = tok([render(ep.msgs) for ep in live], return_tensors="pt", padding=True, truncation=True,
                          max_length=a.max_length, add_special_tokens=False).to(model.device)
                enc.pop("token_type_ids", None)
                with torch.no_grad():
                    gen = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
                for k, (ep, g) in enumerate(zip(live, gen)):
                    out = g[enc["input_ids"].shape[1]:]
                    ep.tok_in += int(enc["attention_mask"][k].sum())
                    ep.tok_out += int((out != tok.pad_token_id).sum())
                    ep.step(tok.decode(out, skip_special_tokens=True))
            for ep in group:
                fh.write(json.dumps(ep.record(name)) + "\n")
                n += 1
            fh.flush()
            print(f"  {n}/{len(episodes)} questions", flush=True)
    print(f"{n} questions answered; answers in {path}")


# ------------------------------------------------------------------------------------------------ main

def clean_lines(path):
    """Records already on disk; a last line cut off by a time limit is dropped and the file rewritten without it."""
    if not os.path.exists(path):
        return []
    good, bad = [], 0
    for l in open(path, encoding="utf-8"):
        try:
            good.append(json.loads(l))
        except ValueError:
            bad += 1
    if bad:
        with open(path, "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in good)
        print(f"dropped {bad} cut-off line(s) from {path}")
    return good

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--work", nargs="*", default=[], help="graph=folder for a domain (the census work folder)")
    ap.add_argument("--work-roots", nargs="*", default=[], help="folders holding one work folder per domain, tried in order")
    ap.add_argument("--wiki-cache", nargs="+", required=True, help="one or more page caches, tried in order")
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", choices=["api", "local"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-cell", type=int, default=50, help="questions per domain and second-hop state")
    ap.add_argument("--limit", type=int, default=0, help="ask only this many (a test)")
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--effort", default="low", help="api: reasoning effort")
    ap.add_argument("--max-cost", type=float, default=0.0, help="api: stop starting new questions above this many dollars")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8, help="local: conversations advanced together")
    ap.add_argument("--max-length", type=int, default=16384)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-option-pages", action="store_true", help="the retrieval baselines' corpus only")
    ap.add_argument("--estimate", action="store_true", help="print the questions per domain and state and a rough cost; ask nothing")
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    ap.add_argument("--anthropic-url", default=os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1"))
    a = ap.parse_args()
    work = dict(x.split("=", 1) for x in a.work)
    items = [json.loads(l) for p in sorted({f for x in a.items for f in glob.glob(x)}) for l in open(p, encoding="utf-8") if l.strip()]
    for g in sorted({it["graph"] for it in items}):
        for r in a.work_roots:
            if g not in work and os.path.isdir(os.path.join(r, g)):
                work[g] = os.path.join(r, g)
        if g not in work:
            print(f"  {g}: no work folder found, its questions are left out", file=sys.stderr)
    rng = random.Random(a.seed)
    cells = {}
    for it in items:
        if it.get("kind") != "hop1" and it["state_1"] == "named" and it["graph"] in work:
            cells.setdefault((it["graph"], it["state_2"]), []).append(it)
    pick = []
    for k in sorted(cells):
        pool = sorted(cells[k], key=lambda it: it["id"])
        pick += rng.sample(pool, min(a.per_cell, len(pool)))
    os.makedirs(a.out, exist_ok=True)
    name = a.model.rstrip("/").split("/")[-1]
    path = os.path.join(a.out, re.sub(r"[^A-Za-z0-9._-]", "_", name) + ".jsonl")
    done = {r["id"] for r in clean_lines(path)}
    todo = [it for it in pick if it["id"] not in done]
    if a.limit:
        rng2 = random.Random(a.seed + 1)
        by = {}
        for it in todo:
            by.setdefault((it["graph"], it["state_2"]), []).append(it)
        todo = [it for k in sorted(by) for it in by[k][:max(1, a.limit // max(1, len(by)))]][:a.limit]
        rng2.shuffle(todo)
    print(f"{name}: {len(pick)} questions selected ({len(done)} already answered), {len(todo)} to ask, up to {a.max_steps} turns each")
    if a.estimate:
        from collections import Counter
        for (g, st), n in sorted(Counter((it["graph"], it["state_2"]) for it in pick).items()):
            print(f"  {g:<22}{st:<8}{n:>5}")
        if a.backend == "api":
            import api_run as A
            pin, pout = A.PRICE.get(a.model, (0, 0))
            per = (10000 * pin + 1500 * pout) / 1e6      # Haiku used 6.4k in and 1.3k out a question with shorter results
            print(f"rough cost at standard prices: ${per * len(todo):.2f} (${per:.4f} a question; the test with --limit gives the real figure)")
        return
    if not todo:
        return
    random.Random(a.seed + 2).shuffle(todo)                 # a cap or a time limit then cuts every cell about evenly
    corpora = {}
    for g in sorted({it["graph"] for it in todo}):
        corpora[g] = Corpus(g, work[g], [it for it in items if it["graph"] == g], a.wiki_cache, not a.no_option_pages)
    episodes = [Episode(it, corpora[it["graph"]], a.max_steps) for it in todo]
    (api_backend if a.backend == "api" else local_backend)(a, episodes, path)


if __name__ == "__main__":
    main()
