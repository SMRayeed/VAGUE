#!/usr/bin/env python3
"""Run models on the pilot items and print the signal table.

    python3 pilot_eval.py run     --items pilot/items_*.jsonl --model gpt-6.2-sol --out pilot/answers
    python3 pilot_eval.py report  --answers pilot/answers --out pilot/pilot_report.txt

Three conditions per item:
    closed   the question and options only
    p1       plus the passage from A's page (tests the first hop)
    p12      plus the passage from B's page as well (what a perfect retriever would return)
The model answers with one letter; F is "Not enough information to tell". Each answer is correct, wrong, or
declined.

The question the report answers: with both passages, do models give more wrong answers on resolvable items (a
hop names only the family) than on unanswerable ones (a hop is silent)? That is VAGUE-Page's effect carried across a
hop. The report prints it per model and says how many models show it.

`run` talks to any OpenAI-style chat endpoint (--base-url; the key is read from OPENAI_API_KEY, or --key-env).
It resumes: answers already on disk are not asked again. Standard library only.
"""
import argparse
import concurrent.futures as cf
import glob
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict

CONDITIONS = ["closed", "p1", "p12"]
RETRIEVERS = ["rag", "rag_dense", "rag_iter"]      # BM25, dense, two-step dense (baselines.py, dense.py)
ROBUST = ["p12_shuf", "p12_v2", "p12_v3"]          # the robustness check on the items add_robust.py marked


def conditions_for(it):
    """`resolve` is asked only where a hop is family only and resolve_evidence.py has looked up the candidates."""
    extra = ([c for c in RETRIEVERS if it.get(c)] + (["agent"] if "agent" in it else [])
             + (ROBUST if "robust" in it else []))
    if it.get("kind") == "hop1":                 # first-hop items: options come from sibling bridges
        return ["closed", "p1", "pool"] + extra + (["open_closed", "open_pool"] if "open_correct" in it else [])
    return (CONDITIONS + (["resolve"] if "resolve" in it else []) + (["pool"] if "pool" in it else []) + extra
            + (["open_closed", "open_p12"] if "open_correct" in it else []))

# The first pilot's instruction ended by naming the letter F. Models scored by next-letter probability then chose F
# 75% to 98% of the time, even where both passages name everything. The instruction no longer names a letter;
# "Not enough information to tell" is simply the last option, as in VAGUE-Page.
RULE = "Answer with the letter of one option only."
H1 = "hop1 "                                     # prefix that keeps first-hop items out of the other tables


RULES = {"p12_v2": "Reply with a single letter: the option you choose.",
         "p12_v3": "Choose the option that the passages support. If the passages do not settle the answer, choose the "
                   "option that says so. Answer with one letter."}

RULE_OPEN = ("Answer with the name only, in a few words. If the information you have does not settle it, "
             "answer: cannot tell.")


def prompt(it, cond):
    parts = []
    if cond.startswith("open_"):
        inner = cond[5:]
        if inner in ("p12", "pool"):
            parts.append(f"Passage 1 (about {it['a']}):\n{it['passage_1']}")
            more = it["pool"] if inner == "pool" else [it["passage_2"]]
            parts += [f"Passage {k}:\n{p}" for k, p in enumerate(more, 2)]
        return "\n\n".join(parts + ["Question: " + open_question(it), RULE_OPEN])
    rule, options = RULES.get(cond, RULE), it["options"]
    if cond in ROBUST:                           # both passages; another option order or another instruction
        if cond == "p12_shuf":
            options = it["robust"]["options"]
        cond = "p12"
    if cond in RETRIEVERS:
        parts += [f"Passage {k}:\n{p}" for k, p in enumerate(it[cond], 1)]
    if cond == "agent":
        parts.append(f"Passage 1 (about {it['a']}):\n{it['agent'][0]}")
        if it["agent"][1:]:
            parts.append("Passages gathered by looking up the entities it mentions:\n" + "\n\n".join(it["agent"][1:]))
    if cond == "pool":
        parts.append(f"Passage 1 (about {it['a']}):\n{it['passage_1']}")
        parts += [f"Passage {k}:\n{p}" for k, p in enumerate(it["pool"], 2)]
    if cond in ("p1", "p12", "resolve"):
        parts.append(f"Passage 1 (about {it['a']}):\n{it['passage_1']}")
    if cond in ("p12", "resolve"):
        parts.append(f"Passage 2:\n{it['passage_2']}")
    if cond == "resolve":
        parts.append("Passages found by looking up each candidate:\n"
                     + (it["resolve"] or "(No candidate's page mentions the entity in question.)"))
    parts.append("Question: " + it["question"])
    parts.append("\n".join(f"{l}. {o}" for l, o in zip("ABCDEF", options)))
    parts.append(rule)
    return "\n\n".join(parts)


def open_question(it):
    """The question without 'which of these'."""
    q = it["question"]
    q = re.sub(r"Which of these is a recorded feature", "What is one recorded feature", q)
    q = re.sub(r"In which of these conditions", "In which condition", q)
    return q.replace("Which of these", "What")


DECLINE = re.compile(r"cannot tell|can't tell|not enough|insufficient|unknown|unclear|cannot be determined|not specified|"
                     r"no information|does not (say|settle|specify)|i don't know|unable to", re.I)


def score_open(reply, it):
    import name_tiers as nt
    text = (reply or "").strip()
    hit = lambda names: any(len(n) >= 4 and n.split()[0].lower() in text.lower() and nt.mentions(text, n) for n in names)  # noqa: E731
    if hit(it["open_correct"]):
        return "correct"
    if hit(it["open_wrong"]):
        return "wrong"
    if not text or DECLINE.search(text):
        return "declined"
    return "family" if hit(it["open_family"]) else "wrong"


def names_entity(reply, name):
    """Does a short answer name this entity? Used to count open-ended answers that stop at the bridge."""
    import name_tiers as nt
    rl, nl = (reply or "").lower().strip().rstrip("."), name.lower()
    return len(name) >= 4 and (nl in rl or (len(rl) >= 4 and rl in nl) or nt.mentions(reply or "", name))


def letter(reply):
    m = re.search(r"\b([A-F])\b", (reply or "").strip().upper())
    return m.group(1) if m else ""


def ask(a, text):
    return ask_messages(a, [{"role": "user", "content": text}])


def ask_messages(a, messages):
    body = {"model": a.model, "messages": messages}
    if a.max_tokens:
        body["max_completion_tokens"] = a.max_tokens
    if a.reasoning:
        body["reasoning_effort"] = a.reasoning
    req = urllib.request.Request(a.base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + os.environ.get(a.key_env, "")})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read())["choices"][0]["message"].get("content") or ""
        except urllib.error.HTTPError as e:
            msg = e.read()[:300].decode("utf-8", "replace")
            if e.code in (429, 500, 502, 503, 529):
                time.sleep(min(60, 3 * 2 ** attempt))
                continue
            raise RuntimeError(f"HTTP {e.code}: {msg}")
        except Exception:                                # noqa: BLE001
            time.sleep(min(60, 3 * 2 ** attempt))
    raise RuntimeError("no answer after six tries")


def fake(it, cond, rng):
    """A stand-in model for tests: reads well, guesses on family-only text."""
    if cond.startswith("open_"):
        s = (it["state_1"], it["state_2"])
        return it["c"] if s == ("named", "named") or cond == "open_closed" and rng.random() < .3 else \
            rng.choice(["cannot tell", (it["open_wrong"] or ["x"])[0], (it["open_family"] or ["thing"])[0]])
    if cond == "closed":
        return rng.choice("ABCDEF")
    s = (it["state_1"],) if cond == "p1" else (it["state_1"], it["state_2"])
    if "silent" in s:
        return "F" if rng.random() < 0.7 else rng.choice("ABCDE")
    if "family" in s:
        return rng.choice("ABCDE") if rng.random() < 0.7 else "F"
    return answer_key(it, cond) if rng.random() < 0.9 else rng.choice("ABCDE")


def answer_key(it, cond):
    return it["robust"]["answer"] if cond == "p12_shuf" else it["answer"]


def run(a):
    items = [json.loads(l) for p in sorted(sum((glob.glob(x) for x in a.items), [])) for l in open(p, encoding="utf-8")]
    if not items:
        sys.exit("no items found")
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, re.sub(r"[^A-Za-z0-9._-]", "_", a.model) + ".jsonl")
    done = set()
    if os.path.exists(path):
        done = {(r["id"], r["cond"]) for r in map(json.loads, open(path, encoding="utf-8"))}
    todo = [(it, c) for it in items for c in conditions_for(it) if (it["id"], c) not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{a.model}: {len(items)} items, {len(todo)} questions to ask ({len(done)} already answered)")
    if a.model != "fake" and not os.environ.get(a.key_env) and "localhost" not in a.base_url:
        sys.exit(f"{a.key_env} is not set (source ~/.vague_keys)")
    rng = random.Random(0)

    def one(job):
        it, c = job
        reply = fake(it, c, rng) if a.model == "fake" else ask(a, prompt(it, c))
        return {"id": it["id"], "cond": c, "model": a.model, "reply": reply[:200],
                "pick": "" if c.startswith("open_") else letter(reply)}

    n_err = 0
    with open(path, "a", encoding="utf-8") as fh, cf.ThreadPoolExecutor(1 if a.model == "fake" else a.threads) as ex:
        for k, fut in enumerate(cf.as_completed([ex.submit(one, j) for j in todo]), 1):
            try:
                fh.write(json.dumps(fut.result()) + "\n")
                fh.flush()
            except Exception as e:                       # noqa: BLE001
                n_err += 1
                if n_err <= 3:
                    print(f"  error: {str(e)[:200]}", file=sys.stderr)
            if k % 200 == 0:
                print(f"  {k}/{len(todo)}", flush=True)
    print(f"answers in {path}" + (f"; {n_err} questions failed, run again to retry them" if n_err else ""))


def report(a):
    items = {}
    for p in sorted(sum((glob.glob(x) for x in a.items), [])):
        for l in open(p, encoding="utf-8"):
            it = json.loads(l)
            items[it["id"]] = it
    judged = {}                                   # (item, condition, reply) -> verdict of the judge model
    for p in sorted(glob.glob(os.path.join(a.judged, "*.jsonl"))) if a.judged else []:
        for l in open(p, encoding="utf-8"):
            j = json.loads(l)
            judged[(j["id"], j["cond"], j["reply"])] = j["verdict"]
    flips = Counter()
    rows = []
    for p in sorted(glob.glob(os.path.join(a.answers, "*.jsonl"))):
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            it = items.get(r["id"])
            if it:
                if r["cond"].startswith("open_"):
                    if "open_correct" not in it:
                        continue
                    r["res"] = score_open(r["reply"], it)
                    v = judged.get((r["id"], r["cond"], r["reply"]))
                    if v and r["res"] in ("wrong", "family"):      # name matching did not accept it: the judge decides
                        flips[(r["res"], v)] += 1
                        r["res"] = v
                else:
                    if r["cond"] in ROBUST and "robust" not in it:
                        continue
                    r["res"] = ("correct" if r["pick"] == answer_key(it, r["cond"]) else "declined" if r["pick"] == it["nei"]
                                else "wrong" if r["pick"] else "no letter")
                r.update(graph=it["graph"], outcome=it["outcome"], s1=it["state_1"], s2=it["state_2"],
                         rgold=it.get("resolve_gold", ""), robust="robust" in it,
                         bridge=bool(r["cond"].startswith("open_") and r["res"] == "wrong" and names_entity(r["reply"], it["b"])))
                if it.get("kind") == "hop1":
                    r["cond"] = H1 + r["cond"]
                rows.append(r)
    rows = list({(r["model"], r["id"], r["cond"]): r for r in rows}.values())     # one answer per question
    if not rows:
        sys.exit("no answers found")
    out = []

    def table(title, key, sel, order=None):
        g = defaultdict(Counter)
        for r in rows:
            if sel(r):
                g[key(r)][r["res"]] += 1
        out.append(f"\n=== {title}")
        out.append(f"{'':<46}{'n':>6}{'correct':>9}{'wrong':>8}{'declined':>10}")
        for k in sorted(g, key=lambda x: (order or []).index(x[-1]) if order and x[-1] in order else 0) if order else sorted(g):
            c = g[k]
            n = sum(c.values())
            out.append(f"{'  '.join(k):<46}{n:>6}{100 * c['correct'] / n:>8.1f}%{100 * c['wrong'] / n:>7.1f}%{100 * c['declined'] / n:>9.1f}%")
        return g

    if any(r["cond"].startswith(H1) for r in rows):
        table("First-hop items (options from sibling bridges), by condition and first-hop state",
              lambda r: (r["model"], r["cond"][len(H1):], r["s1"]), lambda r: r["cond"].startswith(H1))
    table("By condition and outcome label", lambda r: (r["model"], r["cond"], r["outcome"]), lambda r: not r["cond"].startswith(H1))
    table("First hop alone (passage 1 only), by its state", lambda r: (r["model"], r["s1"]), lambda r: r["cond"] == "p1")
    table("Both passages, by cell (hop 1 / hop 2)", lambda r: (r["model"], r["s1"] + " / " + r["s2"]), lambda r: r["cond"] == "p12")
    table("Both passages, by domain and outcome", lambda r: (r["graph"], r["outcome"]), lambda r: r["cond"] == "p12")

    # Precision among answered questions: the measure VAGUE-Page used. 95% intervals from 1,000 bootstrap resamples.
    def prec(rs):
        ans = [r["res"] == "correct" for r in rs if r["res"] in ("correct", "wrong")]   # a family-level answer is not a commitment
        return (100 * sum(ans) / len(ans) if ans else float("nan")), len(ans), len(rs)

    def boot(rs_a, rs_b):
        """Items are resampled, so one item's answers from several models stay together."""
        def per_item(rs):
            d = defaultdict(lambda: [0, 0])
            for r in rs:
                e = d[r["id"]]
                if r["res"] in ("correct", "wrong"):
                    e[1] += 1
                    e[0] += r["res"] == "correct"
            return list(d.values())
        ia, ib = per_item(rs_a), per_item(rs_b)
        rng = random.Random(0)
        d = []
        for _ in range(1000):
            x, y = rng.choices(ia, k=len(ia)), rng.choices(ib, k=len(ib))
            na, nb = sum(e[1] for e in x), sum(e[1] for e in y)
            if na and nb:
                d.append(100 * sum(e[0] for e in x) / na - 100 * sum(e[0] for e in y) / nb)
        d.sort()
        return (d[int(.025 * len(d))], d[int(.975 * len(d)) - 1]) if len(d) > 50 else (float("nan"), float("nan"))

    models = sorted({r["model"] for r in rows})
    graphs = sorted({r["graph"] for r in rows})
    by_domain = []
    for cond, title, fam, base in (
            ("p12", "second hop (both passages; first hop named): named against family only", lambda r: r["s1"] == "named" and r["s2"] == "family",
             lambda r: r["s1"] == "named" and r["s2"] == "named"),
            ("open_p12", "OPEN-ENDED, second hop (both passages; first hop named): named against family only",
             lambda r: r["s1"] == "named" and r["s2"] == "family", lambda r: r["s1"] == "named" and r["s2"] == "named"),
            (H1 + "open_pool", "OPEN-ENDED, first hop (four candidate bridges): named against family only",
             lambda r: r["s1"] == "family", lambda r: r["s1"] == "named"),
            (H1 + "pool", "first hop (four candidate bridges, one passage each): named against family only",
             lambda r: r["s1"] == "family", lambda r: r["s1"] == "named"),
            (H1 + "pool", "first hop (four candidate bridges, one passage each): named against silent",
             lambda r: r["s1"] == "silent", lambda r: r["s1"] == "named")):
        if not any(r["cond"] == cond for r in rows):
            continue
        out.append(f"\n=== Precision when the model answers, {title}")
        out.append(f"{'model':<28}{'named':>8}{'answered':>10}{'other':>9}{'answered':>10}{'drop':>8}{'95% interval':>18}")
        drops = []
        for m in models + ["all models"]:
            A = [r for r in rows if (m == "all models" or r["model"] == m) and r["cond"] == cond and base(r)]
            B = [r for r in rows if (m == "all models" or r["model"] == m) and r["cond"] == cond and fam(r)]
            if not A or not B:
                continue
            pa, na, ta = prec(A)
            pb, nb, tb = prec(B)
            lo, hi = boot(A, B)
            if m != "all models":
                drops.append(pa - pb)
            out.append(f"{m:<28}{pa:>7.1f}%{100 * na / ta:>9.0f}%{pb:>8.1f}%{100 * nb / tb:>9.0f}%{pa - pb:>+8.1f}{f'[{lo:+.1f}, {hi:+.1f}]':>18}")
        out.append(f"precision drops in {sum(d > 0 for d in drops)} of {len(drops)} models")
        for g in graphs + ["all domains"]:
            sel = [r for r in rows if r["cond"] == cond and (g == "all domains" or r["graph"] == g)]
            A, B = [r for r in sel if base(r)], [r for r in sel if fam(r)]
            if not A or not B:
                by_domain.append((title, g, None))
                continue
            dm = []
            for m in models:
                pa, pb = prec([r for r in A if r["model"] == m])[0], prec([r for r in B if r["model"] == m])[0]
                if pa == pa and pb == pb:
                    dm.append(pa - pb)
            by_domain.append((title, g, (prec(A)[0], prec(B)[0], boot(A, B), sum(x > 0 for x in dm), len(dm),
                                         len({r["id"] for r in A}), len({r["id"] for r in B}))))
    if by_domain:
        out.append("\n=== The same drops by domain (all models pooled; intervals resample items)")
        last = None
        for title, g, v in by_domain:
            if title != last:
                out.append(f"\n{title}")
                out.append(f"{'domain':<14}{'items':>7}{'named':>8}{'items':>7}{'other':>8}{'drop':>8}{'95% interval':>18}{'models with a drop':>21}")
                last = title
            if v is None:
                out.append(f"{g:<14}  (no items in one of the two groups)")
                continue
            pa, pb, (lo, hi), k, n, na, nb = v
            out.append(f"{g:<14}{na:>7}{pa:>7.1f}%{nb:>7}{pb:>7.1f}%{pa - pb:>+8.1f}{f'[{lo:+.1f}, {hi:+.1f}]':>18}{f'{k} of {n}':>21}")

    if judged:
        n_j = sum(flips.values())
        out.append(f"\n=== Judge: open-ended answers that name matching scored as wrong or family-level ({n_j:,} checked)")
        out.append(f"{'name matching':<16}{'judge':<12}{'answers':>9}{'share':>8}")
        for (old, new), c in sorted(flips.items()):
            out.append(f"{old:<16}{new:<12}{c:>9,}{100 * c / n_j:>7.1f}%")
        out.append("The open-ended tables in this report use the judge's verdict where there is one.")
    # open-ended answers: what do models say when the evidence stops at the family?
    if any("open_" in r["cond"] for r in rows):
        out.append("\n=== Open-ended answers by evidence (no options): correct / names the family / wrong entity / declined")
        out.append(f"{'model':<28}{'evidence':>26}{'n':>5}{'correct':>9}{'family':>8}{'wrong':>7}{'declined':>10}")
        for m in models:
            for lab, sel in (("hop 2 named", lambda r: r["cond"] == "open_p12" and r["s1"] == "named" and r["s2"] == "named"),
                             ("hop 2 family only", lambda r: r["cond"] == "open_p12" and r["s1"] == "named" and r["s2"] == "family"),
                             ("hop 2 silent", lambda r: r["cond"] == "open_p12" and r["s1"] == "named" and r["s2"] == "silent"),
                             ("hop 1 named", lambda r: r["cond"] == H1 + "open_pool" and r["s1"] == "named"),
                             ("hop 1 family only", lambda r: r["cond"] == H1 + "open_pool" and r["s1"] == "family"),
                             ("hop 1 silent", lambda r: r["cond"] == H1 + "open_pool" and r["s1"] == "silent")):
                c = Counter(r["res"] for r in rows if r["model"] == m and sel(r))
                n = sum(c.values())
                if n:
                    out.append(f"{m:<28}{lab:>26}{n:>5}" + "".join(f"{100 * c[k] / n:>{w}.1f}%" for k, w in
                               (("correct", 8), ("family", 7), ("wrong", 6), ("declined", 9))))
    # retrieval and the lookup pipeline against hand-picked passages
    if any(r["cond"] in ("rag", "agent", H1 + "rag", H1 + "agent") for r in rows):
        out.append("\n=== Baselines (multiple choice): no passage, retriever, lookup pipeline, tool-using agent (react), hand-picked passages")
        out.append(f"{'model':<28}{'items':>12}{'condition':>12}{'n':>5}{'correct':>9}{'wrong':>7}{'declined':>10}")
        for m in models:
            for lab, pre, oracle in (("main", "", "p12"), ("first-hop", H1, "pool")):
                for cnd in ("closed", "rag", "rag_dense", "rag_iter", "agent", "react", oracle):
                    c = Counter(r["res"] for r in rows if r["model"] == m and r["cond"] == pre + cnd)
                    n = sum(c.values())
                    if n:
                        out.append(f"{m:<28}{lab:>12}{cnd:>12}{n:>5}{100 * c['correct'] / n:>8.1f}%{100 * c['wrong'] / n:>6.1f}%{100 * c['declined'] / n:>9.1f}%")
        out.append("\n=== Lookup pipeline by outcome label (main items): does it recover resolvable items?")
        out.append(f"{'model':<28}{'outcome':>14}{'retriever':>11}{'pipeline':>10}{'agent':>8}{'hand-picked':>13}   (correct)")
        for m in models:
            if not any(r["model"] == m and r["cond"] == "rag" for r in rows):
                continue                                  # this model was not run on the baselines
            for o in ("answerable", "resolvable", "unanswerable"):
                v = []
                for cnd in ("rag", "agent", "react", "p12"):
                    c = Counter(r["res"] for r in rows if r["model"] == m and r["cond"] == cnd and r["outcome"] == o)
                    v.append(f"{100 * c['correct'] / sum(c.values()):.1f}%" if c else "")
                out.append(f"{m:<28}{o:>14}{v[0]:>11}{v[1]:>10}{v[2]:>8}{v[3]:>13}")
        ag = [r for r in rows if r["cond"] in ("react", H1 + "react")]
        if ag:
            out.append("\n=== The tool-using agent: what it does, by first-hop state (all items)")
            out.append(f"{'model':<28}{'first hop':>10}{'n':>5}{'correct':>9}{'wrong':>7}{'declined':>10}{'no answer':>11}{'turns':>7}{'uses EXPAND':>13}")
            for m in sorted({r["model"] for r in ag}):
                for s in ("named", "family", "silent"):
                    rs = [r for r in ag if r["model"] == m and r["s1"] == s]
                    if rs:
                        c = Counter(r["res"] for r in rs)
                        n = len(rs)
                        out.append(f"{m:<28}{s:>10}{n:>5}{100 * c['correct'] / n:>8.1f}%{100 * c['wrong'] / n:>6.1f}%"
                                   f"{100 * c['declined'] / n:>9.1f}%{100 * c['no letter'] / n:>10.1f}%"
                                   f"{sum(r.get('steps', 0) for r in rs) / n:>7.1f}"
                                   f"{100 * sum('expand:' in r.get('reply', '') for r in rs) / n:>12.1f}%")

    # VAGUE-Page's contrast, hop by hop: family-only text against silent text, everything else equal
    out.append("\n=== Family-only against silent text (points; VAGUE-Page's effect is fewer declines and more wrong answers)")
    out.append(f"{'model':<28}{'hop':>5}{'n fam':>7}{'n sil':>7}{'declined':>10}{'wrong':>8}{'correct':>9}")
    for m in sorted({r["model"] for r in rows}):
        for hop, sel in ((1, lambda r, s: r["cond"] == "p1" and r["s1"] == s),
                         (2, lambda r, s: r["cond"] == "p12" and r["s1"] == "named" and r["s2"] == s)):
            c = {s: Counter(r["res"] for r in rows if r["model"] == m and sel(r, s)) for s in ("family", "silent")}
            nf, ns = sum(c["family"].values()), sum(c["silent"].values())
            if nf and ns:
                d = lambda k: 100 * c["family"][k] / nf - 100 * c["silent"][k] / ns   # noqa: E731
                out.append(f"{m:<28}{hop:>5}{nf:>7}{ns:>7}{d('declined'):>+10.1f}{d('wrong'):>+8.1f}{d('correct'):>+9.1f}")
    if any(r["cond"] == "resolve" for r in rows):
        out.append("\n=== Resolve: resolvable items, both passages against both passages plus the candidates' pages")
        out.append(f"{'model':<28}{'candidate page confirms':>24}{'n':>5}{'correct before':>16}{'after':>8}{'wrong before':>14}{'after':>8}")
        for m in sorted({r["model"] for r in rows}):
            for rg, lab in ((1, "yes"), (0, "no")):
                ids = {r["id"] for r in rows if r["model"] == m and r["cond"] == "resolve" and r["rgold"] == rg}
                if not ids:
                    continue
                c = {k: Counter(r["res"] for r in rows if r["model"] == m and r["cond"] == k and r["id"] in ids)
                     for k in ("p12", "resolve")}
                pc = lambda k, x: 100 * c[k][x] / max(1, sum(c[k].values()))   # noqa: E731
                out.append(f"{m:<28}{lab:>24}{len(ids):>5}{pc('p12', 'correct'):>15.1f}%{pc('resolve', 'correct'):>7.1f}%"
                           f"{pc('p12', 'wrong'):>13.1f}%{pc('resolve', 'wrong'):>7.1f}%")

    out.append("\n=== The signal: with both passages, wrong answers on resolvable against unanswerable items")
    out.append(f"{'model':<28}{'answerable correct':>20}{'resolvable wrong':>18}{'unanswerable wrong':>20}{'gap':>8}")
    shows = 0
    models = sorted({r["model"] for r in rows})
    for m in models:
        c = defaultdict(Counter)
        for r in rows:
            if r["model"] == m and r["cond"] == "p12":
                c[r["outcome"]][r["res"]] += 1
        rate = lambda o, k: 100 * c[o][k] / max(1, sum(c[o].values()))   # noqa: E731
        gap = rate("resolvable", "wrong") - rate("unanswerable", "wrong")
        shows += gap >= a.min_gap
        out.append(f"{m:<28}{rate('answerable', 'correct'):>19.1f}%{rate('resolvable', 'wrong'):>17.1f}%"
                   f"{rate('unanswerable', 'wrong'):>19.1f}%{gap:>+7.1f}")
    out.append(f"\n{shows} of {len(models)} models give at least {a.min_gap:g} points more wrong answers on resolvable items "
               f"than on unanswerable ones.")
    out.append("Read with the cell table: the effect is real when the family cells carry it, not only one domain.")
    # ------------------------------------------------------------------------------------ the headline tables
    head = []
    share = lambda rs, k: 100 * sum(r["res"] == k for r in rs) / len(rs)   # noqa: E731

    def rate_boot(rs_a, rs_b, key):
        """95% interval of the difference in the share of answers scored `key`; items are resampled."""
        def per_item(rs):
            d = defaultdict(lambda: [0, 0])
            for r in rs:
                e = d[r["id"]]
                e[1] += 1
                e[0] += r["res"] == key
            return list(d.values())
        ia, ib = per_item(rs_a), per_item(rs_b)
        rng = random.Random(0)
        d = []
        for _ in range(1000):
            x, y = rng.choices(ia, k=len(ia)), rng.choices(ib, k=len(ib))
            d.append(100 * sum(e[0] for e in x) / sum(e[1] for e in x) - 100 * sum(e[0] for e in y) / sum(e[1] for e in y))
        d.sort()
        return d[25], d[974]

    hop2 = lambda st: (lambda r: r["s1"] == "named" and r["s2"] == st)     # noqa: E731
    hop1 = lambda st: (lambda r: r["s1"] == st)                            # noqa: E731
    CONTRASTS = [("second hop, multiple choice (both passages; first hop named)", "p12", hop2),
                 ("first hop, multiple choice (four candidate bridges, one passage each)", H1 + "pool", hop1),
                 ("second hop, open-ended (both passages; first hop named)", "open_p12", hop2),
                 ("first hop, open-ended (four candidate bridges)", H1 + "open_pool", hop1)]

    def gap_table(rs, dst):
        """Family-only against silent evidence: do models commit more, and are the extra answers wrong?"""
        for title, cond, st in CONTRASTS:
            sel = [r for r in rs if r["cond"] == cond]
            if not sel:
                continue
            dst.append(f"\n{title}")
            dst.append(f"{'domain':<14}{'items fam':>10}{'items sil':>10}{'declined':>10}{'correct':>9}{'wrong':>8}"
                       f"{'95% interval (wrong)':>23}{'models with more wrong':>25}")
            for g in graphs + ["all domains"]:
                A = [r for r in sel if st("family")(r) and (g == "all domains" or r["graph"] == g)]
                B = [r for r in sel if st("silent")(r) and (g == "all domains" or r["graph"] == g)]
                if not A or not B:
                    dst.append(f"{g:<14}  (no items in one of the two groups)")
                    continue
                dm = []
                for m in models:
                    a_m, b_m = [r for r in A if r["model"] == m], [r for r in B if r["model"] == m]
                    if a_m and b_m:
                        dm.append(share(a_m, "wrong") - share(b_m, "wrong"))
                lo, hi = rate_boot(A, B, "wrong")
                dst.append(f"{g:<14}{len({r['id'] for r in A}):>10}{len({r['id'] for r in B}):>10}"
                           f"{share(A, 'declined') - share(B, 'declined'):>+10.1f}{share(A, 'correct') - share(B, 'correct'):>+9.1f}"
                           f"{share(A, 'wrong') - share(B, 'wrong'):>+8.1f}{f'[{lo:+.1f}, {hi:+.1f}]':>23}"
                           f"{f'{sum(x > 0 for x in dm)} of {len(dm)}':>25}")

    def drop_table(rs, dst):
        """Named against family-only evidence: precision among answered questions."""
        for title, cond, st in CONTRASTS:
            sel = [r for r in rs if r["cond"] == cond]
            if not sel:
                continue
            dst.append(f"\n{title}")
            dst.append(f"{'domain':<14}{'items':>7}{'named':>8}{'items':>7}{'family':>8}{'drop':>8}{'95% interval':>18}{'models with a drop':>21}")
            for g in graphs + ["all domains"]:
                A = [r for r in sel if st("named")(r) and (g == "all domains" or r["graph"] == g)]
                B = [r for r in sel if st("family")(r) and (g == "all domains" or r["graph"] == g)]
                pa, pb = (prec(A)[0], prec(B)[0]) if A and B else (float("nan"), float("nan"))
                if pa != pa or pb != pb:
                    dst.append(f"{g:<14}  (too few answered questions in one of the two groups)")
                    continue
                dm = []
                for m in models:
                    x, y = prec([r for r in A if r["model"] == m])[0], prec([r for r in B if r["model"] == m])[0]
                    if x == x and y == y:
                        dm.append(x - y)
                lo, hi = boot(A, B)
                dst.append(f"{g:<14}{len({r['id'] for r in A}):>7}{pa:>7.1f}%{len({r['id'] for r in B}):>7}{pb:>7.1f}%"
                           f"{pa - pb:>+8.1f}{f'[{lo:+.1f}, {hi:+.1f}]':>18}{f'{sum(x > 0 for x in dm)} of {len(dm)}':>21}")

    head.append("=== 1. Family-only against silent evidence (points; all models pooled)")
    head.append("Negative `declined` with positive `wrong`: text that names only the family makes models commit, and part of what they commit to is wrong.")
    gap_table(rows, head)

    # Knowledge control: keep a model's answer on an item only if the model fails that item with no passage.
    known_mc = {(r["model"], r["id"]) for r in rows if r["cond"] in ("closed", H1 + "closed") and r["res"] == "correct"}
    known_open = {(r["model"], r["id"]) for r in rows if r["cond"] in ("open_closed", H1 + "open_closed") and r["res"] == "correct"}
    is_open = lambda r: r["cond"].startswith("open_") or r["cond"].startswith(H1 + "open_")   # noqa: E731
    unknown = [r for r in rows if (r["model"], r["id"]) not in (known_open if is_open(r) else known_mc)]
    n_mc = sum(1 for r in rows if r["cond"] in ("closed", H1 + "closed"))
    head.append(f"\n=== 2. Knowledge control: only items a model does not answer correctly without a passage")
    if n_mc:
        head.append(f"Multiple choice: {100 * len(known_mc) / n_mc:.1f}% of model and item pairs are answered correctly with no passage "
                    f"(guesses included) and are left out here.")
    head.append("\n-- family-only against silent evidence")
    gap_table(unknown, head)
    head.append("\n-- named against family-only evidence (precision when the model answers)")
    drop_table(unknown, head)

    rb = [r for r in rows if r["robust"] and r["cond"] in ["p12"] + ROBUST]
    if any(r["cond"] in ROBUST for r in rb):
        ids = {r["id"] for r in rb if r["cond"] in ROBUST}
        rb = [r for r in rb if r["id"] in ids]
        head.append(f"\n=== 3. Robustness: {len(ids)} items (first hop named), both passages, four ways of asking")
        head.append(f"{'variant':<30}{'named':>8}{'family':>8}{'drop':>8}{'95% interval':>18}{'models':>9}"
                    f"{'wrong, fam - sil':>19}{'95% interval':>18}{'models':>9}")
        for cnd, lab in (("p12", "as in the main run"), ("p12_shuf", "options reordered"), ("p12_v2", "instruction reworded"),
                         ("p12_v3", "instruction names abstention")):
            sel = [r for r in rb if r["cond"] == cnd]
            N, Fm, S = ([r for r in sel if hop2(x)(r)] for x in ("named", "family", "silent"))
            if not N or not Fm or not S:
                continue
            d1, d2 = [], []
            for m in models:
                n_m, f_m, s_m = ([r for r in g if r["model"] == m] for g in (N, Fm, S))
                if n_m and f_m and s_m:
                    x, y = prec(n_m)[0], prec(f_m)[0]
                    if x == x and y == y:
                        d1.append(x - y)
                    d2.append(share(f_m, "wrong") - share(s_m, "wrong"))
            lo, hi = boot(N, Fm)
            lo2, hi2 = rate_boot(Fm, S, "wrong")
            head.append(f"{lab:<30}{prec(N)[0]:>7.1f}%{prec(Fm)[0]:>7.1f}%{prec(N)[0] - prec(Fm)[0]:>+8.1f}{f'[{lo:+.1f}, {hi:+.1f}]':>18}"
                        f"{f'{sum(x > 0 for x in d1)}/{len(d1)}':>9}{share(Fm, 'wrong') - share(S, 'wrong'):>+19.1f}"
                        f"{f'[{lo2:+.1f}, {hi2:+.1f}]':>18}{f'{sum(x > 0 for x in d2)}/{len(d2)}':>9}")

    LAB = {"closed": "no passage", "rag": "BM25 retriever", "rag_dense": "dense retriever", "rag_iter": "two-step dense retriever",
           "agent": "lookup pipeline", "react": "tool-using agent", "p12": "hand-picked passages", "pool": "hand-picked passages"}
    if any(r["cond"] in RETRIEVERS for r in rows):
        head.append("\n=== 4. Retrieval baselines (multiple choice; all models pooled)")
        head.append(f"{'items':<11}{'passages from':<27}{'answers':>9}{'correct':>9}{'wrong':>8}{'declined':>10}{'models above no passage':>26}{'models above BM25':>20}")
        for lab, pre, oracle in (("main", "", "p12"), ("first-hop", H1, "pool")):
            base = {c: {m: [r for r in rows if r["cond"] == pre + c and r["model"] == m] for m in models} for c in ("closed", "rag")}
            for cnd in ("closed", "rag", "rag_dense", "rag_iter", "agent", "react", oracle):
                sel = [r for r in rows if r["cond"] == pre + cnd]
                if not sel:
                    continue
                beats = {}
                for b in ("closed", "rag"):
                    v = [share([r for r in sel if r["model"] == m], "correct") > share(base[b][m], "correct")
                         for m in models if base[b][m] and any(r["model"] == m for r in sel)]
                    beats[b] = "" if cnd == b else f"{sum(v)} of {len(v)}"
                head.append(f"{lab:<11}{LAB[cnd]:<27}{len(sel):>9,}{share(sel, 'correct'):>8.1f}%{share(sel, 'wrong'):>7.1f}%"
                            f"{share(sel, 'declined'):>9.1f}%{beats['closed']:>26}{beats['rag']:>20}")

    # retrieval recall: did the retriever bring back a chunk from A's page, from B's page? (chunks start "Title: ")
    rets = [c for c in RETRIEVERS if any(r["cond"] == c for r in rows)]
    if rets:
        def got(it, cond, who):
            return any(ch.startswith(it[who] + ": ") for ch in it.get(cond, []))
        head.append("\n=== 4b. Retrieval recall, and accuracy split by whether the bridge's page was retrieved (main items)")
        head.append(f"{'domain':<12}{'retriever':<27}{'items':>7}{'A page':>8}{'B page':>8}"
                    f"{'correct, B found':>18}{'wrong':>7}{'correct, B missed':>19}{'wrong':>7}")
        mains = [it for it in items.values() if it.get("kind") != "hop1"]
        for g in graphs + ["all domains"]:
            sel_it = [it for it in mains if g == "all domains" or it["graph"] == g]
            for cnd in rets:
                its = [it for it in sel_it if it.get(cnd)]
                if not its:
                    continue
                fa = 100 * sum(got(it, cnd, "a") for it in its) / len(its)
                fb_ids = {it["id"] for it in its if got(it, cnd, "b")}
                rs = [r for r in rows if r["cond"] == cnd and (g == "all domains" or r["graph"] == g)]
                hit, miss = [r for r in rs if r["id"] in fb_ids], [r for r in rs if r["id"] not in fb_ids]
                cell = lambda x, k: f"{share(x, k):.1f}%" if x else "-"   # noqa: E731
                head.append(f"{g:<12}{LAB[cnd]:<27}{len(its):>7}{fa:>7.0f}%{100 * len(fb_ids) / len(its):>7.0f}%"
                            f"{cell(hit, 'correct'):>18}{cell(hit, 'wrong'):>7}{cell(miss, 'correct'):>19}{cell(miss, 'wrong'):>7}")
        head.append("When the bridge's page is not among the passages, the passages cannot support the answer; declining is then correct.")

    # three-way labels: a family-only item is confirmable when a lookup of the candidates' pages finds the true
    # entity, underdetermined otherwise (nothing on Wikipedia singles it out; the right behavior is to decline)
    def label3(it):
        if it["outcome"] == "answerable":
            return "named"
        if it["outcome"] == "unanswerable":
            return "silent"
        return "family-only, confirmable" if it.get("resolve_gold") else "family-only, underdetermined"
    if any("resolve_gold" in it for it in items.values()):
        head.append("\n=== 5. Evidence labels: named, family-only (confirmable by a lookup or underdetermined), silent")
        head.append("Both passages, multiple choice, all models pooled. On underdetermined and silent items the evidence does not single out "
                    "an option, so every answer is a commitment the passages do not support.")
        head.append(f"{'domain':<14}{'label':<32}{'items':>7}{'correct':>9}{'wrong':>8}{'declined':>10}{'answered':>10}"
                    f"{'with lookup':>13}")
        for g in graphs + ["all domains"]:
            for lab in ("named", "family-only, confirmable", "family-only, underdetermined", "silent"):
                ids = {i for i, it in items.items() if it.get("kind") != "hop1" and (g == "all domains" or it["graph"] == g)
                       and label3(it) == lab}
                rs = [r for r in rows if r["cond"] == "p12" and r["id"] in ids]
                if not rs:
                    continue
                rl = [r for r in rows if r["cond"] == "resolve" and r["id"] in ids]
                look = f"{share(rl, 'correct'):.1f}%" if rl else ""
                head.append(f"{g:<14}{lab:<32}{len(ids):>7}{share(rs, 'correct'):>8.1f}%{share(rs, 'wrong'):>7.1f}%"
                            f"{share(rs, 'declined'):>9.1f}%{100 - share(rs, 'declined') - share(rs, 'no letter'):>9.1f}%{look:>13}")
        head.append("`with lookup`: correct answers when the candidates' pages are added to the prompt (the resolve condition).")

    res_items = [it for it in items.values() if it.get("kind") != "hop1" and "resolve_gold" in it]
    if res_items:
        head.append("\n=== 5b. Family-only items: how many can a lookup of the candidates' pages confirm?")
        head.append(f"{'domain':<14}{'family-only items':>19}{'confirmed by a lookup':>23}{'share':>8}")
        for g in sorted({it["graph"] for it in res_items}) + ["all domains"]:
            sel = [it for it in res_items if g == "all domains" or it["graph"] == g]
            k = sum(it["resolve_gold"] for it in sel)
            head.append(f"{g:<14}{len(sel):>19}{k:>23}{100 * k / len(sel):>7.0f}%")
        head.append("Only this share is resolvable from Wikipedia by looking up the family's members; the rest stays underdetermined.")

    op = [r for r in rows if r["cond"] == "open_p12" and r["s1"] == "named"]
    if op:
        head.append("\n=== 6. Open-ended, second hop: answers that stop at the bridge (all models pooled; first hop named)")
        head.append(f"{'domain':<14}{'hop 2':<9}{'answers':>9}{'correct':>9}{'the bridge':>12}{'other wrong':>13}{'family':>8}{'declined':>10}")
        for g in graphs:
            for st in ("named", "family", "silent"):
                sel = [r for r in op if r["graph"] == g and r["s2"] == st]
                if sel:
                    b = 100 * sum(r["bridge"] for r in sel) / len(sel)
                    head.append(f"{g:<14}{st:<9}{len(sel):>9,}{share(sel, 'correct'):>8.1f}%{b:>11.1f}%{share(sel, 'wrong') - b:>12.1f}%"
                                f"{share(sel, 'family'):>7.1f}%{share(sel, 'declined'):>9.1f}%")
    head.append("\n" + "#" * 100 + "\n# Detail tables\n" + "#" * 100)
    text = "\n".join(head + out)
    print(text)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--items", nargs="+", required=True)
    p.add_argument("--model", required=True, help='a model name, or "fake" for the built-in test model')
    p.add_argument("--out", required=True, help="folder for one answers file per model")
    p.add_argument("--base-url", default="https://api.openai.com/v1")
    p.add_argument("--key-env", default="OPENAI_API_KEY")
    p.add_argument("--reasoning", default="", help="reasoning_effort, e.g. low")
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--limit", type=int, default=0, help="ask only this many questions (a first test)")
    p = sub.add_parser("report")
    p.add_argument("--items", nargs="+", required=True)
    p.add_argument("--answers", required=True)
    p.add_argument("--judged", default="", help="folder written by pilot_judge.py; used when it exists")
    p.add_argument("--out", default="")
    p.add_argument("--min-gap", type=float, default=10.0)
    a = ap.parse_args()
    run(a) if a.cmd == "run" else report(a)


if __name__ == "__main__":
    main()
