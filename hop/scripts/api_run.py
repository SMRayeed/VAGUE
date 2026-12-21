#!/usr/bin/env python3
"""Closed models on the evaluation set through the OpenAI Responses API or the Claude Messages API: a priced test
run, then the Batch run (OpenAI Batch API or Claude Message Batches API, both half price). Models whose name starts
with "claude-" go to Anthropic; the rest go to OpenAI.

    python3 api_run.py test   --items 'eval4/items_*.jsonl' --models gpt-6.2-sol gpt-6-luna --out eval4/api_test
    python3 api_run.py cost   --items 'eval4/items_*.jsonl' --answers eval4/api_test
    python3 api_run.py submit --items 'eval4/items_*.jsonl' --models gpt-6.2-sol gpt-6-luna --out eval4/api_batch
    python3 api_run.py status --out eval4/api_batch
    python3 api_run.py fetch  --items 'eval4/items_*.jsonl' --out eval4/api_batch

Jobs (the same prompts as the open models, pilot_eval.prompt):
    core    main questions with no passage and with both passages; first-hop questions with no passage and with
            the five passages; multiple choice; the lowest reasoning effort
    open    main questions without options, no passage and both passages; the lowest reasoning effort
    reason  main questions, both passages, high reasoning effort (all of them, or --reason-n of them)
The API has no "reasoning off" for these models, so the lowest effort is the "off" arm; every answer records its
reasoning tokens, so answers given with no reasoning at all can be counted separately.

test    asks a stratified sample (--test-main main questions, --test-hop1 first-hop questions) every job, at
        standard prices, and prints the measured tokens, the cost of the test, and the projected Batch cost of
        the full run. Nothing is sent in Batch until you run submit.
submit  writes one Batch file per model and effort, uploads it, creates the batch (24 h window, half price) and
        refuses to start if the projection from the test answers exceeds --cap dollars.
status  shows each batch; fetch downloads finished batches into <out>/answers/<model>@<effort>.jsonl, in the
        same format as the open models' answers (id, cond, model, pick, reply) plus status and token counts.

Needs OPENAI_API_KEY and/or ANTHROPIC_API_KEY in the environment (source ~/.vague_keys). Standard library only.
Claude Fable 5.2 and Opus 5.5 always think adaptively; at low effort they may skip it. Every answer records the
thinking tokens it used.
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
import uuid
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_eval import prompt  # noqa: E402

_FINAL = [re.compile(p, re.I) for p in (
    r"(?:final\s+)?answer\s*(?:is|:|=)?\s*[:\-]?\s*\**\s*\(?\b([A-F])\b\)?",       # "the answer is C", "Answer: C"
    r"(?:correct|best)\s+(?:option|choice|answer)\s*(?:is|:)?\s*\**\s*\(?\b([A-F])\b\)?",
    r"(?:option|choice)\s+\**\(?\b([A-F])\b\)?\**\s*(?:is\s+(?:correct|the\s+answer|right))")]
_BOLD = re.compile(r"\*\*\s*\(?([A-F])\)?[.):]?\s*\*\*")
_LEAD = re.compile(r"^\s*\**\s*\(?([A-F])\)?(?:[.):]|\*\*|[ \t]*\n|\s*$)")
_LAST = re.compile(r"(?:^|\n)\s*\**\(?([A-F])\)?(?:[.):]|\*\*|\s*$)")


def letter(reply):
    """The option letter a reply settles on. A short reply ("D", "D. Officer of ...") gives its leading letter; a
    reply that reasons first gives its final statement ("the answer is C", "**C**", a closing line "C."), the last one
    if there are several. Empty when no letter can be read."""
    t = (reply or "").strip()
    if not t:
        return ""
    if len(t) <= 160:
        m = _LEAD.match(t)
        if m:
            return m.group(1).upper()
    for pat in _FINAL:
        hits = [m.group(1) for m in pat.finditer(t) if m.group(1)]
        if hits:
            return hits[-1].upper()
    bold = _BOLD.findall(t)
    if bold:
        return bold[-1].upper()
    last = _LAST.findall(t)
    if last:
        return last[-1].upper()
    m = _LEAD.match(t)
    return m.group(1).upper() if m else ""

# dollars per million tokens, standard input / output (Batch is half); developers.openai.com/api/docs/pricing, Dec 2026
PRICE = {"gpt-6.2-sol": (2.00, 10.00), "gpt-6.1-sol": (2.00, 10.00), "gpt-6-luna": (0.10, 0.50),
         "gpt-6.2-astra": (8.00, 40.00), "gpt-6.1-terra": (1.00, 5.00),
         # platform.claude.com/docs/en/about-claude/pricing, Dec 2026 (Haiku: prompts up to 100k tokens)
         "claude-fable-5-2": (8.00, 40.00), "claude-opus-5-5": (4.00, 20.00), "claude-sonnet-5-5": (2.00, 10.00),
         "claude-haiku-5-5": (0.10, 0.50)}
JOBS = {"core": {"main": ["closed", "p12"], "hop1": ["closed", "pool"]},
        "open": {"main": ["open_closed", "open_p12"], "hop1": []},
        "reason": {"main": ["p12"], "hop1": []}}
MAXOUT = {"low": 4000, "minimal": 4000, "medium": 16000, "high": 25000, "xhigh": 32000, "max": 64000}
ANTHROPIC_VERSION = "2023-06-01"


def claude(model):
    return model.startswith("claude-")


def read_items(patterns):
    out = []
    for p in sorted({f for x in patterns for f in glob.glob(x)}):
        out += [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    if not out:
        sys.exit(f"no items match {patterns}")
    return out


def is_hop1(it):
    return it.get("kind") == "hop1"


def requests_for(items, job, effort, model):
    """(custom_id, item, cond, effort) for one job."""
    out = []
    for it in items:
        for cond in JOBS[job]["hop1" if is_hop1(it) else "main"]:
            if cond.startswith("open_") and "open_correct" not in it:
                continue
            out.append((f"{it['id']}|{cond}|{effort}", it, cond, effort))
    return out


def body(model, text, effort):
    if claude(model):
        return {"model": model, "max_tokens": MAXOUT.get(effort, 16000), "messages": [{"role": "user", "content": text}],
                "thinking": {"type": "adaptive"}, "output_config": {"effort": effort}}
    return {"model": model, "input": [{"role": "user", "content": text}], "reasoning": {"effort": effort},
            "max_output_tokens": MAXOUT.get(effort, 16000), "store": False}


def parse(resp):
    """Text, status and token counts of one Responses API or Messages API result."""
    if resp.get("type") == "message":                                   # Claude
        text = "".join(c.get("text", "") for c in resp.get("content", []) if c.get("type") == "text")
        u = resp.get("usage") or {}
        stop = resp.get("stop_reason") or ""
        return {"text": text.strip(), "status": "completed" if stop in ("end_turn", "stop_sequence") else stop,
                "reason_why": "" if stop in ("end_turn", "stop_sequence") else stop,
                "in": u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0) + u.get("cache_read_input_tokens", 0),
                "cached": u.get("cache_read_input_tokens", 0), "out": u.get("output_tokens", 0),
                "reasoning": (u.get("output_tokens_details") or {}).get("thinking_tokens", 0)}
    text = "".join(c.get("text", "") for o in resp.get("output", []) if o.get("type") == "message"
                   for c in o.get("content", []) if c.get("type") in ("output_text", "text"))
    u = resp.get("usage") or {}
    return {"text": text.strip(), "status": resp.get("status", ""),
            "reason_why": (resp.get("incomplete_details") or {}).get("reason", ""),
            "in": u.get("input_tokens", 0), "cached": (u.get("input_tokens_details") or {}).get("cached_tokens", 0),
            "out": u.get("output_tokens", 0), "reasoning": (u.get("output_tokens_details") or {}).get("reasoning_tokens", 0)}


def record(model, it, cond, effort, p):
    t = p["text"]
    return {"id": it["id"], "cond": cond, "model": f"{model}@{effort}", "effort": effort, "reply": t[:300],
            "reply_end": t[-300:] if len(t) > 300 else "", "reply_chars": len(t),
            "pick": "" if cond.startswith("open_") else letter(t), "status": p["status"],
            "reason_why": p["reason_why"], "in": p["in"], "cached": p["cached"], "out": p["out"], "reasoning": p["reasoning"]}


# ---------------------------------------------------------------------------------------------------- HTTP
def api(a, method, path, data=None, raw=False, ctype="application/json", anthropic=False):
    if anthropic:
        url = path if path.startswith("http") else a.anthropic_url.rstrip("/") + path
        head = {"x-api-key": os.environ.get("ANTHROPIC_API_KEY", ""), "anthropic-version": ANTHROPIC_VERSION}
    else:
        url = a.base_url.rstrip("/") + path
        head = {"Authorization": "Bearer " + os.environ.get("OPENAI_API_KEY", "")}
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={**head, **({"Content-Type": ctype} if data is not None else {})})
    for attempt in range(7):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                b = r.read()
                return b if raw else json.loads(b)
        except urllib.error.HTTPError as e:
            msg = e.read()[:400].decode("utf-8", "replace")
            if e.code in (408, 409, 429, 500, 502, 503, 504, 529) and attempt < 6:
                time.sleep(min(90, 4 * 2 ** attempt))
                continue
            raise RuntimeError(f"HTTP {e.code} on {path}: {msg}")
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt < 6:
                time.sleep(min(90, 4 * 2 ** attempt))
                continue
            raise RuntimeError(f"no connection to {path}: {e}")


def need_key(a, models):
    local = lambda u: "localhost" in u or "127.0.0.1" in u  # noqa: E731
    if any(not claude(m) for m in models) and not os.environ.get("OPENAI_API_KEY") and not local(a.base_url):
        sys.exit("OPENAI_API_KEY is not set: add it to ~/.vague_keys")
    if any(claude(m) for m in models) and not os.environ.get("ANTHROPIC_API_KEY") and not local(a.anthropic_url):
        sys.exit("ANTHROPIC_API_KEY is not set: add it to ~/.vague_keys")


# ---------------------------------------------------------------------------------------------------- test
def sample(items, n_main, n_hop1, seed):
    """Main questions with an entity-level first hop, spread over domain x second-hop state; first-hop questions over
    domain x first-hop state."""
    rng = random.Random(seed)
    cells = defaultdict(list)
    for it in items:
        if is_hop1(it):
            cells[("h1", it["graph"], it["state_1"])].append(it)
        elif it["state_1"] == "named":
            cells[("m", it["graph"], it["state_2"])].append(it)
    out = []
    for kind, n in (("m", n_main), ("h1", n_hop1)):
        keys = sorted(k for k in cells if k[0] == kind)
        if not keys:
            continue
        per = max(1, n // len(keys))
        for k in keys:
            pool = sorted(cells[k], key=lambda it: it["id"])
            out += rng.sample(pool, min(per, len(pool)))
    return out


def run_sync(a, model, reqs, path):
    done = set()
    if os.path.exists(path):
        done = {(r["id"], r["cond"], r["effort"]) for r in map(json.loads, open(path, encoding="utf-8"))}
    todo = [r for r in reqs if (r[1]["id"], r[2], r[3]) not in done]
    print(f"  {model}: {len(todo)} requests ({len(done)} already answered)", flush=True)
    n_err = 0

    def one(r):
        _cid, it, cond, effort = r
        data = json.dumps(body(model, prompt(it, cond), effort)).encode()
        return record(model, it, cond, effort, parse(api(a, "POST", "/messages", data, anthropic=True) if claude(model)
                                                       else api(a, "POST", "/responses", data)))

    with open(path, "a", encoding="utf-8") as fh, cf.ThreadPoolExecutor(a.threads) as ex:
        for k, fut in enumerate(cf.as_completed([ex.submit(one, r) for r in todo]), 1):
            try:
                fh.write(json.dumps(fut.result()) + "\n")
                fh.flush()
            except Exception as e:                                  # noqa: BLE001
                n_err += 1
                if n_err <= 3:
                    print(f"    error: {str(e)[:300]}", file=sys.stderr)
            if k % 50 == 0:
                print(f"    {k}/{len(todo)}", flush=True)
    if n_err:
        print(f"    {n_err} requests failed; run the same command again to retry them")


def cmd_test(a):
    need_key(a, a.models)
    items = read_items(a.items)
    pick = sample(items, a.test_main, a.test_hop1, a.seed)
    os.makedirs(a.out, exist_ok=True)
    print(f"test: {sum(not is_hop1(i) for i in pick)} main and {sum(is_hop1(i) for i in pick)} first-hop questions")
    for m in a.models:
        reqs = requests_for(pick, "core", a.low, m) + (requests_for(pick, "open", a.low, m) if a.open else []) + \
               sum((requests_for([i for i in pick if not is_hop1(i)], "reason", e, m) for e in a.high), [])
        run_sync(a, m, reqs, os.path.join(a.out, f"{m}.jsonl"))
    a.answers = a.out
    cmd_cost(a)


# ---------------------------------------------------------------------------------------------------- cost
def measured(answers_dir):
    """(model, effort, cond) -> list of (in, out) token counts from answers already on disk."""
    tok = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(answers_dir, "*.jsonl"))):
        for r in map(json.loads, open(p, encoding="utf-8")):
            tok[(r["model"].split("@")[0], r["effort"], r["cond"])].append((r["in"], r["out"], r.get("reasoning", 0)))
    return tok


def plan_counts(items, reason_n):
    """Questions per (job, cond) in the full run."""
    main = [i for i in items if not is_hop1(i)]
    hop1 = [i for i in items if is_hop1(i)]
    n = {("core", "closed"): len(main) + len(hop1), ("core", "p12"): len(main), ("core", "pool"): len(hop1),
         ("open", "open_closed"): sum("open_correct" in i for i in main), ("open", "open_p12"): sum("open_correct" in i for i in main),
         ("reason", "p12"): min(reason_n, len(main)) if reason_n else len(main)}
    return n


def summary(a, items):
    """Sanity check on the test answers: with both passages, how often each model answers right, wrong or declines,
    by the state of the second hop (first hop entity-level). Small n: this checks the pipeline, not the result."""
    by = {i["id"]: i for i in items}
    cnt = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    for p in sorted(glob.glob(os.path.join(a.answers, "*.jsonl"))):
        for r in map(json.loads, open(p, encoding="utf-8")):
            it = by.get(r["id"])
            if not it or r["cond"] != "p12" or it["state_1"] != "named":
                continue
            k = 0 if r["pick"] == it["answer"] else (2 if r["pick"] == it["nei"] else 1)
            cnt[r["model"]][it["state_2"]][k] += 1
    if not cnt:
        return
    print("\n=== Both passages, first hop entity-level: right / wrong / declined, by second hop (a pipeline check, small n)")
    for m in sorted(cnt):
        print(f"{m:<24}" + "".join(f"{s_:>10}: {v[0]:>2} / {v[1]:>2} / {v[2]:>2}" for s_, v in sorted(cnt[m].items())))
    bad = 0
    for p in sorted(glob.glob(os.path.join(a.answers, "*.jsonl"))):
        for r in map(json.loads, open(p, encoding="utf-8")):
            bad += (not r["cond"].startswith("open_") and not r["pick"]) or r["status"] != "completed"
    print(f"answers with no letter or not completed: {bad}")


def cmd_cost(a, only=None):
    items = read_items(a.items)
    tok = measured(a.answers)
    for pair in a.proxy:                                   # project an untested model from a tested one's tokens
        tgt, _, src = pair.partition("=")
        for (m, e, c), v in list(tok.items()):
            if m == src and not any(k[0] == tgt for k in tok if k[1] == e and k[2] == c):
                tok[(tgt, e, c)] = v
        print(f"projecting {tgt} from the tokens {src} used in the test, at {tgt}'s prices")
    if only:
        tok = {k: v for k, v in tok.items() if k[0] in only}
    if not tok:
        sys.exit(f"no answers in {a.answers}" + (f" for {', '.join(only)}" if only else ""))
    models = sorted({k[0] for k in tok})
    n = plan_counts(items, a.reason_n)
    print("\n=== Measured on the test questions (mean tokens per request)")
    print(f"{'model':<19}{'effort':<8}{'condition':<13}{'n':>5}{'input':>8}{'output':>8}{'of it reasoning':>17}{'no reasoning':>14}{'test $':>9}")
    spent = 0.0
    for (m, e, c), v in sorted(tok.items()):
        pin, pout = PRICE.get(m, (0, 0))
        cost = sum(x[0] for x in v) / 1e6 * pin + sum(x[1] for x in v) / 1e6 * pout
        spent += cost
        print(f"{m:<19}{e:<8}{c:<13}{len(v):>5}{sum(x[0] for x in v) / len(v):>8.0f}{sum(x[1] for x in v) / len(v):>8.0f}"
              f"{sum(x[2] for x in v) / len(v):>17.0f}{sum(x[2] == 0 for x in v) / len(v):>13.0%}{cost:>9.3f}")
    print(f"test cost, standard prices: ${spent:.2f}")
    print(f"\n=== Projected full run, Batch prices (half of standard); reasoning on {n[('reason', 'p12')]:,} main questions")
    print(f"{'model':<19}{'core':>9}{'open':>9}" + "".join(f"{'reason ' + e:>15}" for e in a.high) + f"{'total':>9}")
    grand = 0.0

    def job_cost(m, job, eff):
        pin, pout = PRICE.get(m, (0, 0))
        s_ = 0.0
        for (j, c), cnt in n.items():
            v = tok.get((m, eff, c)) if j == job else None
            if v:
                s_ += cnt * (sum(x[0] for x in v) / len(v) * pin + sum(x[1] for x in v) / len(v) * pout) / 1e6 / 2
        return s_
    for m in models:
        row = [job_cost(m, "core", a.low), job_cost(m, "open", a.low) if a.open else 0.0] + [job_cost(m, "reason", e) for e in a.high]
        grand += sum(row)
        print(f"{m:<19}{row[0]:>9.2f}{row[1]:>9.2f}" + "".join(f"{x:>15.2f}" for x in row[2:]) + f"{sum(row):>9.2f}")
    print(f"{'all models':<19}{grand:>{18 + 15 * len(a.high) + 9}.2f}")
    if not only:
        summary(a, items)
    return grand


# ---------------------------------------------------------------------------------------------------- batch
def multipart(fields, fname, content):
    bnd = "----vague" + uuid.uuid4().hex
    parts = [f'--{bnd}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields.items()]
    parts.append(f'--{bnd}\r\nContent-Disposition: form-data; name="file"; filename="{fname}"\r\n'
                 f"Content-Type: application/jsonl\r\n\r\n".encode() + content + b"\r\n")
    return b"".join(parts) + f"--{bnd}--\r\n".encode(), f"multipart/form-data; boundary={bnd}"


def cmd_submit(a):
    need_key(a, a.models)
    items = read_items(a.items)
    if a.test_answers and os.path.isdir(a.test_answers):
        a.answers = a.test_answers
        proj = cmd_cost(a, only=set(a.models))
        if proj > a.cap:
            sys.exit(f"\nprojected ${proj:.2f} is above the cap of ${a.cap:.2f}; nothing submitted (raise --cap to go ahead)")
    else:
        sys.exit("no test answers to project the cost from; run the test first (or pass --test-answers)")
    os.makedirs(a.out, exist_ok=True)
    state_p = os.path.join(a.out, "batches.json")
    state = json.load(open(state_p)) if os.path.exists(state_p) else {}
    main = [i for i in items if not is_hop1(i)]
    rng = random.Random(a.seed)
    reason_items = sorted(rng.sample(main, a.reason_n), key=lambda i: i["id"]) if a.reason_n and a.reason_n < len(main) else main
    for m in a.models:
        for eff, reqs in [(a.low, requests_for(items, "core", a.low, m) + (requests_for(items, "open", a.low, m) if a.open else []))] + \
                         [(e, requests_for(reason_items, "reason", e, m)) for e in a.high]:
            key = f"{m}@{eff}"
            if key in state and state[key].get("status") not in ("failed", "expired", "cancelled", "canceled"):
                print(f"{key}: already submitted ({state[key]['id']}); skipped")
                continue
            if claude(m):                       # Claude ids allow only letters, digits, - and _: number them, keep a lookup
                ids = {f"q{k:06d}": cid for k, (cid, _it, _c, _e) in enumerate(reqs)}
                mpath = os.path.join(a.out, f"ids_{key}.json")
                json.dump(ids, open(mpath, "w"))
                payload = json.dumps({"requests": [{"custom_id": f"q{k:06d}", "params": body(m, prompt(it, cond), e)}
                                                   for k, (_cid, it, cond, e) in enumerate(reqs)]}).encode()
                open(os.path.join(a.out, f"input_{key}.json"), "wb").write(payload)
                b = api(a, "POST", "/messages/batches", payload, anthropic=True)
                state[key] = {"id": b["id"], "status": b.get("processing_status", ""), "n": len(reqs),
                              "provider": "anthropic", "ids": mpath}
                json.dump(state, open(state_p, "w"), indent=1)
                print(f"{key}: {len(reqs):,} requests submitted as {b['id']}")
                continue
            lines = [json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/responses",
                                 "body": body(m, prompt(it, cond), e)}) for cid, it, cond, e in reqs]
            data = ("\n".join(lines) + "\n").encode()
            fpath = os.path.join(a.out, f"input_{key}.jsonl")
            open(fpath, "wb").write(data)
            mp, ctype = multipart({"purpose": "batch"}, os.path.basename(fpath), data)
            f = api(a, "POST", "/files", mp, ctype=ctype)
            b = api(a, "POST", "/batches", json.dumps({"input_file_id": f["id"], "endpoint": "/v1/responses",
                                                        "completion_window": "24h",
                                                        "metadata": {"project": "vague", "run": key}}).encode())
            state[key] = {"id": b["id"], "status": b.get("status", ""), "n": len(lines), "input_file": f["id"]}
            json.dump(state, open(state_p, "w"), indent=1)
            print(f"{key}: {len(lines):,} requests submitted as {b['id']}")
    print(f"batches recorded in {state_p}; check with: status")


def cmd_status(a):
    state_p = os.path.join(a.out, "batches.json")
    state = json.load(open(state_p)) if os.path.exists(state_p) else {}
    need_key(a, [k.split("@")[0] for k in state])
    for key, s in state.items():
        if s.get("provider") == "anthropic":
            b = api(a, "GET", f"/messages/batches/{s['id']}", anthropic=True)
            rc = b.get("request_counts") or {}
            s.update(status=b.get("processing_status", ""), results_url=b.get("results_url"))
            print(f"{key:<24}{s['id']:<42}{s['status']:<12} succeeded {rc.get('succeeded', 0):,} / {s['n']:,}, "
                  f"errored {rc.get('errored', 0):,}, expired {rc.get('expired', 0):,}, still processing {rc.get('processing', 0):,}")
            continue
        b = api(a, "GET", f"/batches/{s['id']}")
        s.update(status=b.get("status", ""), output_file=b.get("output_file_id"), error_file=b.get("error_file_id"))
        rc = b.get("request_counts") or {}
        print(f"{key:<24}{s['id']:<42}{s['status']:<12} done {rc.get('completed', 0):,} / {rc.get('total', s['n']):,}, failed {rc.get('failed', 0):,}")
    json.dump(state, open(state_p, "w"), indent=1)


def cmd_fetch(a):
    items = {i["id"]: i for i in read_items(a.items)}
    state_p = os.path.join(a.out, "batches.json")
    state = json.load(open(state_p)) if os.path.exists(state_p) else {}
    need_key(a, [k.split("@")[0] for k in state])
    os.makedirs(os.path.join(a.out, "answers"), exist_ok=True)
    for key, s in state.items():
        if s.get("provider") == "anthropic":
            b = api(a, "GET", f"/messages/batches/{s['id']}", anthropic=True)
            if b.get("processing_status") != "ended" or not b.get("results_url"):
                print(f"{key}: {b.get('processing_status')}; not fetched")
                continue
            ids = json.load(open(s["ids"]))
            m = key.split("@")[0]
            dst = os.path.join(a.out, "answers", f"{key}.jsonl")
            n_ok = n_bad = 0
            with open(dst, "w", encoding="utf-8") as fh:
                for l in api(a, "GET", b["results_url"], raw=True, anthropic=True).decode("utf-8").splitlines():
                    if not l.strip():
                        continue
                    r = json.loads(l)
                    iid, cond, eff = ids[r["custom_id"]].split("|")
                    res = r.get("result") or {}
                    if res.get("type") == "succeeded" and iid in items:
                        fh.write(json.dumps(record(m, items[iid], cond, eff, parse(res["message"]))) + "\n")
                        n_ok += 1
                    else:
                        n_bad += 1
            print(f"{key}: {n_ok:,} answers in {dst}" + (f"; {n_bad:,} errored or expired (not billed)" if n_bad else ""))
            continue
        b = api(a, "GET", f"/batches/{s['id']}")
        if b.get("status") != "completed":
            print(f"{key}: {b.get('status')}; not fetched")
            continue
        m = key.split("@")[0]
        dst = os.path.join(a.out, "answers", f"{key}.jsonl")
        n_ok = n_bad = 0
        with open(dst, "w", encoding="utf-8") as fh:
            for fid in (b.get("output_file_id"), b.get("error_file_id")):
                if not fid:
                    continue
                for l in api(a, "GET", f"/files/{fid}/content", raw=True).decode("utf-8").splitlines():
                    r = json.loads(l)
                    iid, cond, eff = r["custom_id"].split("|")
                    resp = (r.get("response") or {})
                    if resp.get("status_code") == 200 and iid in items:
                        fh.write(json.dumps(record(m, items[iid], cond, eff, parse(resp["body"]))) + "\n")
                        n_ok += 1
                    else:
                        n_bad += 1
        print(f"{key}: {n_ok:,} answers in {dst}" + (f"; {n_bad:,} failed (resubmit them with submit)" if n_bad else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["test", "cost", "submit", "status", "fetch"])
    ap.add_argument("--items", nargs="+", default=["eval4/items_*.jsonl"])
    ap.add_argument("--models", nargs="+", default=["gpt-6.2-sol", "gpt-6-luna"])
    ap.add_argument("--out", default="eval4/api_test")
    ap.add_argument("--answers", default="eval4/api_test", help="test answers, for cost")
    ap.add_argument("--test-answers", default="eval4/api_test", help="for submit: the test answers the cost is projected from")
    ap.add_argument("--low", default="low", help="the lowest effort the models accept")
    ap.add_argument("--high", nargs="*", default=["high"], help="efforts for the reasoning job (high xhigh max); none to skip it")
    ap.add_argument("--no-open", dest="open", action="store_false", help="leave out the open-ended job")
    ap.add_argument("--test-main", type=int, default=60)
    ap.add_argument("--test-hop1", type=int, default=20)
    ap.add_argument("--reason-n", type=int, default=0, help="main questions in the reasoning run; 0 is all")
    ap.add_argument("--cap", type=float, default=55.0, help="dollars; submit stops if the projection is higher")
    ap.add_argument("--proxy", nargs="*", default=[], help="model=tested_model: project an untested model's cost "
                    "from another model's measured tokens, e.g. gpt-6.2-astra=gpt-6.2-sol")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    ap.add_argument("--anthropic-url", default=os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1"))
    a = ap.parse_args()
    {"test": cmd_test, "cost": cmd_cost, "submit": cmd_submit, "status": cmd_status, "fetch": cmd_fetch}[a.step](a)


if __name__ == "__main__":
    main()
