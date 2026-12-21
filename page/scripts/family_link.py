#!/usr/bin/env python3
"""Finding the family on the page: an embedding entity linker, and a model that chooses among the families found.

Two commands, both run from work/ on the paper's 410 family-only edges.

    # 1. SapBERT links page mentions to ontology categories (one short job)
    python3 ../scripts/family_link.py link --encoder cambridgeltl/SapBERT-from-PubMedBERT-fulltext --gpu \\
        --links-out families_sapbert.jsonl

    # 2. a model picks one family per question (one short job per model)
    python3 ../scripts/family_link.py pick --pick-model Qwen/Qwen2.5-32B-Instruct --gpu --dtype bfloat16 \\
        --families string --style all --picks-out picks_string_all_<model>.csv

link   Every word sequence of the page (1 to --max-ngram words) is a candidate mention. Mentions and category
       names are embedded, and a mention is linked to its nearest category when the cosine is at least --min-sim.
       The file keeps every link with its similarity, so the report can apply any stricter threshold.

pick   --families string   the categories found by word match on the Wikipedia page (the paper's method)
       --families string_all  the same on the page and the PubMed abstracts together
       --families FILE     the categories in a link file, at --tau
       --style capped      the first ten families in page order, one question (the paper's method)
       --style all         every usable family: groups of ten in page order, and the winners of the groups
                           meet in a further round, until one family is left

The prompt is the one candidate_check.py uses. Each (drug, relation) pair is asked once.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ext_common import World, add_args, key_of, clean_wikitext, toks     # noqa: E402

STOP = set("a an the of in on at to for by with from and or but as is are was were be been it its this that these those which who whom "
           "may can has have had not no also such than then into over under after before during between within without other more most "
           "used use using include includes including due".split())
ASK = "Answer with the letter of one option only."


# ------------------------------------------------------------------ encoders
class TestEncoder:
    """Character trigram counts; only for the tests, which run without torch."""
    def encode(self, texts):
        out = []
        for t in texts:
            v = {}
            s = "  " + t.lower() + "  "
            for i in range(len(s) - 2):
                h = int(hashlib.md5(s[i:i + 3].encode()).hexdigest()[:6], 16) % 512
                v[h] = v.get(h, 0) + 1.0
            n = math.sqrt(sum(x * x for x in v.values())) or 1.0
            out.append({k: x / n for k, x in v.items()})
        return out

    def nearest(self, ments, cats, min_sim):
        for i, m in enumerate(ments):
            best, bj = -1.0, -1
            for j, c in enumerate(cats):
                s = sum(x * c.get(k, 0.0) for k, x in m.items())
                if s > best:
                    best, bj = s, j
            if best >= min_sim:
                yield i, bj, best


class BertEncoder:
    def __init__(self, name, gpu, batch):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch, self.bs = torch, batch
        self.dev = "cuda" if (gpu and torch.cuda.is_available()) else "cpu"
        print(f"loading {name} on {self.dev}", file=sys.stderr)
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(self.dev).eval()
        if self.dev == "cuda":
            self.model = self.model.half()

    def encode(self, texts):
        torch, out = self.torch, []
        with torch.no_grad():
            for b in range(0, len(texts), self.bs):
                enc = self.tok(texts[b:b + self.bs], padding=True, truncation=True, max_length=25, return_tensors="pt").to(self.dev)
                v = self.model(**enc).last_hidden_state[:, 0, :].float()
                out.append(torch.nn.functional.normalize(v, dim=-1))
                if (b // self.bs) % 200 == 0:
                    print(f"    embedded {b:,}/{len(texts):,}", file=sys.stderr, flush=True)
        return torch.cat(out) if out else torch.zeros((0, 1))

    def nearest(self, ments, cats, min_sim):
        torch = self.torch
        for b in range(0, ments.shape[0], 8192):
            sim, idx = (ments[b:b + 8192] @ cats.T).max(dim=-1)
            for i in torch.nonzero(sim >= min_sim).flatten().tolist():
                yield b + i, idx[i].item(), sim[i].item()


def mentions_of(text, max_n):
    """Candidate mentions: word sequences that do not start or end on a function word, with their first position."""
    low = clean_wikitext(text).lower()
    words = [(m.group(0), m.start()) for m in re.finditer(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", low)]
    out = {}
    for i in range(len(words)):
        if words[i][0] in STOP or words[i][0].isdigit():
            continue
        for n in range(1, max_n + 1):
            if i + n > len(words):
                break
            last = words[i + n - 1][0]
            if last in STOP or last.isdigit():
                continue
            g = " ".join(x[0] for x in words[i:i + n])
            if len(g) >= 4 and g not in out:
                out[g] = words[i][1]
    return out


def cmd_link(a):
    w = World(a)
    items = w.items()
    cats, _, cat_size = w.categories()
    srcs = sorted({it["src"] for it in items})
    if a.limit:
        srcs = srcs[:a.limit]
    per, vocab = {}, {}
    for s in srcs:
        per[s] = mentions_of(w.text(s, False) or "", a.max_ngram)
        for g in per[s]:
            vocab.setdefault(g, len(vocab))
    ments = list(vocab)
    print(f"{len(items)} family-only edges, {len(srcs)} pages, {len(ments):,} distinct candidate mentions, {len(cats):,} ontology categories")
    enc = TestEncoder() if a.encoder == "test" else BertEncoder(a.encoder, a.gpu, a.batch_size)
    cv = enc.encode([c.lower() for c in cats])
    mv = enc.encode(ments)
    link = {}
    for i, j, s in enc.nearest(mv, cv, a.min_sim):
        link[ments[i]] = (cats[j], round(float(s), 4))
    print(f"{len(link):,} mentions link to a category at cosine {a.min_sim} or above")
    n = 0
    with open(a.links_out, "w", encoding="utf-8") as fh:
        for s in srcs:
            best = {}
            for g, pos in per[s].items():
                if g in link:
                    c, sim = link[g]
                    if c not in best or sim > best[c]["sim"] or (sim == best[c]["sim"] and pos < best[c]["pos"]):
                        best[c] = {"fam": c, "sim": sim, "pos": min(pos, best[c]["pos"]) if c in best else pos, "mention": g, "size": cat_size[c]}
                    else:
                        best[c]["pos"] = min(best[c]["pos"], pos)
            fams = sorted(best.values(), key=lambda d: (d["pos"], d["fam"]))
            n += len(fams)
            fh.write(json.dumps({"source": s, "encoder": a.encoder, "families": fams}) + "\n")
    print(f"wrote {a.links_out}: {n / max(1, len(srcs)):.1f} linked categories per page")


def read_links(path, tau, max_set):
    """source -> (all linked families at tau in page order, the usable ones)."""
    out = {}
    for line in open(path, encoding="utf-8"):
        d = json.loads(line)
        fams = [f for f in d["families"] if f["sim"] >= tau]
        out[d["source"]] = ([f["fam"] for f in fams], [f["fam"] for f in fams if f["size"] <= max_set])
    return out


def attach_families(w, items, families, tau):
    if families in ("string", "string_all"):
        w.string_families(items, extra=(families == "string_all"))
        for it in items:
            it["found"], it["fams"] = it["found_string"], it["fams_string"]
    else:
        links = read_links(families, tau, w.a.max_set)
        for it in items:
            it["found"], it["fams"] = links.get(it["src"], ([], []))
    return items


class FirstScorer:
    """Stands in for a model in the tests: always prefers the first option."""
    def score(self, prompts, n_letters):
        return [[-float(i) for i in range(n)] for n in n_letters]


def cmd_pick(a):
    from abstain_probe import LETTERS, question_for
    from candidate_check import PICK_ASK
    from recover import snippet
    w = World(a)
    items = attach_families(w, w.items(), a.families, a.tau)
    k = max(2, min(a.max_fams, len(LETTERS)))
    asks = {}
    for it in items:
        asks.setdefault((it["src"], it["rel"]), it["fams"])
    memo = {}
    if os.path.exists(a.picks_out + ".cache.jsonl"):
        for line in open(a.picks_out + ".cache.jsonl", encoding="utf-8"):
            try:
                h, lp = json.loads(line); memo[h] = lp
            except ValueError:
                pass

    def prompt(src, rel, group):
        page = snippet(w.text(src, a.families == "string_all") or "", group, lead=400, win=150, cap=1800)
        opts = "\n".join(f"{LETTERS[i]}. {f}" for i, f in enumerate(group))
        return f"Passage:\n{page}\n\nQuestion: {question_for(rel, src)}\n{PICK_ASK}\nOptions:\n{opts}\n{ASK}"

    scorer = [None]

    def run(prompts, sizes):
        todo = [(p, n) for p, n in zip(prompts, sizes) if hashlib.sha1(p.encode()).hexdigest() not in memo]
        if todo:
            if scorer[0] is None:
                if a.pick_model == "test":
                    scorer[0] = FirstScorer()
                else:
                    from abstain_probe import LetterScorer
                    scorer[0] = LetterScorer(a.pick_model, a.threads, a.batch_size, a.gpu, a.dtype)
            todo.sort(key=lambda t: -len(t[0]))
            with open(a.picks_out + ".cache.jsonl", "a", encoding="utf-8") as fh:
                for b in range(0, len(todo), 64):
                    chunk = todo[b:b + 64]
                    got = scorer[0].score([p for p, _ in chunk], [n for _, n in chunk])
                    for (p, _), lp in zip(chunk, got):
                        h = hashlib.sha1(p.encode()).hexdigest()
                        memo[h] = lp
                        fh.write(json.dumps([h, lp]) + "\n")
                    fh.flush()
                    print(f"    scored {min(b + 64, len(todo)):,}/{len(todo):,}", file=sys.stderr, flush=True)
        return [memo[hashlib.sha1(p.encode()).hexdigest()] for p in prompts]

    state = {q: (list(f[:k]) if a.style == "capped" else list(f)) for q, f in asks.items()}
    shown = {q: list(f) for q, f in state.items()}
    conf, rounds, calls = {}, 0, 0
    while True:
        jobs = []
        for q, fams in state.items():
            if len(fams) > 1:
                for g in range(0, len(fams), k):
                    grp = fams[g:g + k]
                    if len(grp) > 1:
                        jobs.append((q, g, grp))
        if not jobs:
            break
        rounds += 1
        calls += len(jobs)
        print(f"  round {rounds}: {len(jobs):,} questions", file=sys.stderr)
        got = run([prompt(q[0], q[1], grp) for q, _, grp in jobs], [len(grp) for _, _, grp in jobs])
        win = {}
        for (q, g, grp), lp in zip(jobs, got):
            b = max(range(len(grp)), key=lambda i: lp[i])
            win[(q, g)] = (grp[b], math.exp(lp[b]))
        for q, fams in list(state.items()):
            if len(fams) > 1:
                nxt = []
                for g in range(0, len(fams), k):
                    grp = fams[g:g + k]
                    if len(grp) == 1:
                        nxt.append(grp[0])
                    else:
                        nxt.append(win[(q, g)][0]); conf[q] = win[(q, g)][1]
                state[q] = nxt
    rows = []
    for it in items:
        q = (it["src"], it["rel"])
        if not shown[q]:
            continue
        rows.append({"source": it["src"], "target": it["tgt"], "relation": it["rel"], "n_found": len(it["fams"]), "n_shown": len(shown[q]),
                     "shown": json.dumps(shown[q]), "pick": state[q][0], "p_pick": round(conf.get(q, 1.0), 4)})
    with open(a.picks_out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["source", "target", "relation", "n_found", "n_shown", "shown", "pick", "p_pick"])
        wr.writeheader(); wr.writerows(rows)
    print(f"{len(items)} edges, {len(asks)} (drug, relation) pairs, {calls:,} model questions in {rounds} round(s)")
    print(f"wrote {a.picks_out}: {len(rows):,} picks (families: {a.families}, style: {a.style}, model: {a.pick_model})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    l = add_args(sub.add_parser("link"))
    l.add_argument("--encoder", default="cambridgeltl/SapBERT-from-PubMedBERT-fulltext")
    l.add_argument("--max-ngram", type=int, default=5)
    l.add_argument("--min-sim", type=float, default=0.80)
    l.add_argument("--batch-size", type=int, default=512)
    l.add_argument("--gpu", action="store_true")
    l.add_argument("--links-out", default="families_sapbert.jsonl")
    l.add_argument("--limit", type=int, default=0, help="first N pages only (tests)")
    p = add_args(sub.add_parser("pick"))
    p.add_argument("--pick-model", required=True)
    p.add_argument("--families", default="string")
    p.add_argument("--tau", type=float, default=0.90)
    p.add_argument("--style", choices=["capped", "all"], default="all")
    p.add_argument("--picks-out", required=True)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--dtype", default="float32")
    a = ap.parse_args()
    (cmd_link if a.cmd == "link" else cmd_pick)(a)


if __name__ == "__main__":
    main()
