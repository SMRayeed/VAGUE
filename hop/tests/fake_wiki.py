"""A stand-in for the Wikipedia API, served from a fixture's caches, so the fetching code path can be tested
with no network. Answers the three queries the census sends: article source, redirects to an article, and the
title a name resolves to. Used by `chain_census.py --fake-wiki DIR`.
"""
import os
import sys
import urllib.parse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import name_tiers as nt  # noqa: E402


class FakeFetcher:
    def __init__(self, root):
        self.wiki, self.names = os.path.join(root, "cache", "wiki"), os.path.join(root, "cache", "names")
        self.n_req = 0

    def _final(self, title):
        return (nt.read_names(self.names, "final", title) or {}).get("final", title) or title

    def get(self, url):
        self.n_req += 1
        q = {k: v[0] for k, v in urllib.parse.parse_qs(urllib.parse.urlparse(url).query).items()}
        titles = q["titles"].split("|")
        assert len(titles) <= 50, "the API takes at most 50 titles"
        redirects, pages, done = [], [], set()
        for t in titles:
            f = self._final(t)
            if f != t:
                redirects.append({"from": t, "to": f})
            if f in done:
                continue
            done.add(f)
            text = nt.read_article(self.wiki, f)
            page = {"title": f}
            if not text and not (nt.read_names(self.names, "redir", f) or {}).get("vernacular"):
                page["missing"] = True
            elif q.get("prop") == "revisions":
                page["revisions"] = [{"slots": {"main": {"content": text or ""}}}]
            elif q.get("prop") == "redirects":
                page["redirects"] = [{"title": x} for x in (nt.read_names(self.names, "redir", f) or {}).get("vernacular", [])]
            pages.append(page)
        return {"batchcomplete": True, "query": {"redirects": redirects, "pages": pages}}

    def report(self):
        return f"{self.n_req:,} requests to the fake Wikipedia"
