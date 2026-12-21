#!/usr/bin/env python3
"""Scholarly abstracts as evidence text: do they name a paper's topic, only its field, or neither? (pilot)

    python3 openalex_probe.py --out results/scholar_abstracts --cache cache/openalex [--topics 150 --works 10]

OpenAlex files every work under a topic, and every topic under a subfield, a field and a domain
("Graph Neural Networks" -> "Artificial Intelligence" -> "Computer Science" -> "Physical Sciences"). For a sample
of topics this script reads the abstracts of works filed under each, and labels each abstract against its own
topic as in the census:
    named    the topic's name occurs (strict), or one of OpenAlex's keywords for the topic occurs (loose)
    family   only the subfield's or the field's name occurs
    silent   none of them
Chance: the same labels for an unrelated topic from another field, on the same abstract. A family label is
useful only when its rate is well above chance (the census asks for three times).

Abstracts can carry a hop only where a graph links one work to another entity that the abstract would name; this
pilot measures the first condition: whether abstracts state topics at the family level at all.
Responses are cached. Set OPENALEX_API_KEY in the environment if your OpenAlex account has one.
Standard library only.
"""
import argparse
import hashlib
import json
import os
import random
import re
import time
import urllib.parse
import urllib.request
from collections import Counter

API = "https://api.openalex.org"


def get(path, params, cache, gap=1.0):
    key = os.environ.get("OPENALEX_API_KEY")
    if key:
        params = dict(params, api_key=key)
    url = f"{API}/{path}?{urllib.parse.urlencode(params)}"
    h = hashlib.sha1(url.replace(key or "\0", "").encode()).hexdigest()
    p = os.path.join(cache, h + ".json")
    if os.path.exists(p):
        return json.load(open(p, encoding="utf-8"))
    for k in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ara-research-pilot"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.loads(r.read().decode("utf-8"))
            json.dump(data, open(p, "w", encoding="utf-8"))
            time.sleep(gap)
            return data
        except Exception as e:                       # noqa: BLE001
            if k == 4:
                raise
            wait = int(getattr(e, "headers", {}).get("Retry-After") or 0) if getattr(e, "code", 0) == 429 else 0
            time.sleep(max(wait, 5 * 2 ** k))


def abstract(inv):
    if not inv:
        return ""
    pos = {}
    for w, idx in inv.items():
        for i in idx:
            pos[i] = w
    return " ".join(pos[i] for i in sorted(pos))


def has(text, phrase):
    phrase = phrase.strip().lower()
    return len(phrase) >= 4 and re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", text) is not None


def label(text, t, loose):
    kw = [k.get("display_name", "") if isinstance(k, dict) else str(k) for k in (t.get("keywords") or [])]
    names = [t["display_name"]] + (kw if loose else [])
    if any(has(text, n) for n in names):
        return "named"
    if any(has(text, t[k]["display_name"]) for k in ("subfield", "field") if t.get(k)):
        return "family"
    return "silent"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--topics", type=int, default=150)
    ap.add_argument("--works", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    topics, page = [], 1
    while True:
        d = get("topics", {"per-page": 200, "page": page,
                           "select": "id,display_name,keywords,subfield,field,domain"}, a.cache)
        topics += d.get("results", [])
        if len(d.get("results", [])) < 200 or page >= 40:
            break
        page += 1
    rng = random.Random(a.seed)
    rng.shuffle(topics)
    print(f"{len(topics):,} OpenAlex topics; sampling {a.topics}", flush=True)
    by_field = {}
    for t in topics:
        by_field.setdefault(t["field"]["display_name"], []).append(t)
    rows = []
    for t in topics[:a.topics]:
        d = get("works", {"filter": f"primary_topic.id:{t['id'].split('/')[-1]},has_abstract:true", "per-page": a.works,
                          "select": "id,title,abstract_inverted_index", "sort": "cited_by_count:desc"}, a.cache)
        others = [o for f, ts in by_field.items() if f != t["field"]["display_name"] for o in ts]
        for w in d.get("results", []):
            text = abstract(w.get("abstract_inverted_index")).lower()
            if len(text) < 300:
                continue
            u = rng.choice(others)
            rows.append({"topic": t["display_name"], "subfield": t["subfield"]["display_name"],
                         "field": t["field"]["display_name"], "work": w["id"], "chars": len(text),
                         "strict": label(text, t, False), "loose": label(text, t, True),
                         "chance_strict": label(text, u, False), "chance_loose": label(text, u, True)})
    if not rows:
        raise SystemExit("no abstracts read")
    import csv
    with open(os.path.join(a.out, "abstracts.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out = [f"# OpenAlex abstracts as evidence text: {len(rows):,} abstracts under {len({r['topic'] for r in rows})} topics",
           f"{'matching':<10}{'':<12}{'named':>8}{'family':>8}{'silent':>8}"]
    for m in ("strict", "loose"):
        for lab, key in (("own topic", m), ("chance", "chance_" + m)):
            c = Counter(r[key] for r in rows)
            out.append(f"{m:<10}{lab:<12}" + "".join(f"{100 * c[s] / len(rows):>7.1f}%" for s in ("named", "family", "silent")))
    fam = Counter(r["strict"] for r in rows)["family"] / len(rows)
    ch = Counter(r["chance_strict"] for r in rows)["family"] / len(rows)
    out.append(f"family-only rate {100 * fam:.1f}% against chance {100 * ch:.1f}%: lift {fam / ch if ch else float('inf'):.1f} "
               f"(the census asks for at least 3)")
    by = Counter((r["field"], r["strict"]) for r in rows)
    out.append(f"\n{'field':<40}{'abstracts':>10}{'named':>8}{'family':>8}{'silent':>8}")
    for f in sorted({r["field"] for r in rows}):
        n = sum(by[(f, s)] for s in ("named", "family", "silent"))
        out.append(f"{f[:39]:<40}{n:>10}" + "".join(f"{100 * by[(f, s)] / n:>7.0f}%" for s in ("named", "family", "silent")))
    text = "\n".join(out)
    print(text)
    open(os.path.join(a.out, "abstracts.txt"), "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
