#!/usr/bin/env python3
"""Two more retrieval baselines over the same corpus the BM25 retriever uses. Adds two fields to the items, in place:

    rag_dense   the top --k chunks for the question by a dense retriever (BGE by default);
    rag_iter    two-step retrieval: the top two chunks for the question, then the top two new chunks for the
                question joined with the best chunk of the first step. The second query carries the names the
                first chunk mentions, so it can reach the bridge's page. No model writes the query and no label
                is used.

    python3 dense.py --graph primekg --work work/primekg --items full/items_primekg.jsonl full/items_hop1_primekg.jsonl

Existing fields and ids are not touched, so answers already on disk stay valid. The corpus is rebuilt from the
page cache exactly as baselines.py built it; nothing is fetched. Chunk embeddings are saved next to the items and
reused. `--model fake` uses word-overlap vectors and needs no GPU (tests).
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import name_tiers as nt  # noqa: E402
import chain_census as cc  # noqa: E402
from baselines import build_corpus  # noqa: E402
from cleantext import clean_wikitext  # noqa: E402

QUERY_PREFIX = {"bge": "Represent this sentence for searching relevant passages: ", "e5": "query: "}
DOC_PREFIX = {"e5": "passage: "}
WORD = re.compile(r"[a-z0-9]+")


class FakeIndex:
    """Word-overlap vectors, for tests."""
    def __init__(self, docs):
        self.vecs = [self._v(d) for d in docs]

    @staticmethod
    def _v(text):
        tf = Counter(WORD.findall(text.lower()))
        n = math.sqrt(sum(c * c for c in tf.values())) or 1.0
        return {w: c / n for w, c in tf.items()}

    def search(self, queries, k, skip=None):
        out = []
        for qi, q in enumerate(queries):
            v = self._v(q)
            sc = sorted(((sum(x * d.get(w, 0.0) for w, x in v.items()), i) for i, d in enumerate(self.vecs)
                         if not skip or i not in skip[qi]), reverse=True)
            out.append([i for _s, i in sc[:k]])
        return out


class DenseIndex:
    def __init__(self, docs, model_id, cache, batch, max_length):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch, self.batch, self.max_length = torch, batch, max_length
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModel.from_pretrained(model_id).to(self.dev).eval()
        if self.dev == "cuda":
            self.model.half()
        kind = "e5" if "e5" in model_id.lower() else "bge"
        self.qp, self.dp = QUERY_PREFIX.get(kind, ""), DOC_PREFIX.get(kind, "")
        self.mean_pool = kind == "e5"
        sig = hashlib.sha1((model_id + "\n" + "\n".join(docs)).encode("utf-8")).hexdigest()[:16]
        emb = None
        if cache and os.path.exists(cache):
            saved = torch.load(cache, map_location="cpu")
            if saved.get("sig") == sig:
                emb = saved["emb"]
                print(f"  reusing {len(emb):,} chunk embeddings from {cache}", flush=True)
        if emb is None:
            emb = self.embed([self.dp + d for d in docs], progress=True)
            if cache:
                torch.save({"sig": sig, "emb": emb}, cache)
        self.emb = emb.to(self.dev)

    def embed(self, texts, progress=False):
        torch = self.torch
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))        # similar lengths together
        out = torch.zeros(len(texts), self.model.config.hidden_size, dtype=torch.float32)
        for s in range(0, len(order), self.batch):
            idx = order[s:s + self.batch]
            enc = self.tok([texts[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                           max_length=self.max_length).to(self.dev)
            with torch.no_grad():
                h = self.model(**enc).last_hidden_state.float()
            if self.mean_pool:
                m = enc["attention_mask"].unsqueeze(-1).float()
                v = (h * m).sum(1) / m.sum(1).clamp(min=1)
            else:
                v = h[:, 0]                                                    # BGE: the first token
            out[idx] = torch.nn.functional.normalize(v, dim=-1).cpu()
            if progress and (s // self.batch) % 100 == 0:
                print(f"  embedded {min(s + self.batch, len(order)):,}/{len(order):,} chunks", flush=True)
        return out

    def search(self, queries, k, skip=None):
        torch = self.torch
        q = self.embed([self.qp + x for x in queries]).to(self.dev)
        out = []
        for s in range(0, len(queries), 256):
            sim = q[s:s + 256] @ self.emb.T
            if skip:
                for r, banned in enumerate(skip[s:s + 256]):
                    if banned:
                        sim[r, torch.tensor(sorted(banned), device=self.dev)] = -2.0
            out += sim.topk(min(k, sim.shape[1]), dim=-1).indices.cpu().tolist()
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--wiki-cache", default="cache/wiki")
    ap.add_argument("--names-cache", default="cache/names")
    ap.add_argument("--model", default="BAAI/bge-base-en-v1.5", help='a Hugging Face encoder, or "fake" for tests')
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--max-length", type=int, default=320)
    ap.add_argument("--emb-cache", default="", help="file for the chunk embeddings (default: next to the first items file)")
    a = ap.parse_args()
    spec = cc.load_spec(a.graph, a.work)
    if spec.get("binomials"):
        os.environ["NT_ABBREV_BINOMIALS"] = "1"
    G = cc.Graph(a.work, spec)
    files = [p for p in a.items if os.path.exists(p)]
    data = {p: [json.loads(l) for l in open(p, encoding="utf-8")] for p in files}
    items = [it for p in files for it in data[p]]
    if not items:
        sys.exit(f"{a.graph}: no items found")
    cleaned = {}

    def page(title):
        if title not in cleaned:
            raw = nt.read_article(a.wiki_cache, title)
            cleaned[title] = clean_wikitext(raw) if raw else ""
        return cleaned[title]

    docs, _owner, _sibs, titles = build_corpus(items, G, page)
    print(f"{a.graph}: retrieval corpus of {len(docs):,} chunks from {len(titles):,} pages (the BM25 retriever's corpus)", flush=True)
    if a.model == "fake":
        index = FakeIndex(docs)
    else:
        cache = a.emb_cache or os.path.join(os.path.dirname(os.path.abspath(files[0])), f"dense_{a.graph}.pt")
        index = DenseIndex(docs, a.model, cache, a.batch, a.max_length)
    qs = [it["question"] for it in items]
    top = index.search(qs, a.k)
    first = [t[:2] for t in top]
    second = index.search([q + " " + docs[f[0]][:600] if f else q for q, f in zip(qs, first)], 2, skip=[set(f) for f in first])
    for it, t, f, s2 in zip(items, top, first, second):
        it["rag_dense"] = [docs[i] for i in t]
        it["rag_iter"] = [docs[i] for i in f + s2]
    for p in files:
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            for it in data[p]:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")
        os.replace(tmp, p)
    # how often does each retriever bring back a chunk from the bridge's page? (a description, not a label it used)
    def from_bridge(key):
        return 100 * sum(any(c.startswith(it["b"] + ": ") for c in it.get(key, [])) for it in items) / len(items)
    print(f"{a.graph}: {len(items)} items; a chunk from the bridge's page is among the passages for "
          f"BM25 {from_bridge('rag'):.0f}%, dense {from_bridge('rag_dense'):.0f}%, two-step {from_bridge('rag_iter'):.0f}%")


if __name__ == "__main__":
    main()
