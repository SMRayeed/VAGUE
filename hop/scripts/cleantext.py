"""Wikipedia source to readable prose, and the passage a retriever would return.

Copied unchanged from VAGUE-Page (scripts/recover.py: clean_wikitext and snippet), so that page states here are
measured on the same cleaned text VAGUE-Page shows to its models. Standard library only.
"""
import re


def _drop_balanced(t, open_, close_):
    """Remove every outermost open_...close_ span, nesting included."""
    pat = re.compile(re.escape(open_) + "|" + re.escape(close_))
    out, depth, last, opened = [], 0, 0, 0
    for m in pat.finditer(t):
        if m.group() == open_:
            if depth == 0:
                out.append(t[last:m.start()])
                opened = m.start()
            depth += 1
        elif depth:
            depth -= 1
            if depth == 0:
                last = m.end()
    out.append(t[opened:] if depth else t[last:])
    return "".join(out)


_PREFIXED = re.compile(r"\[\[\s*(?:file|image|category|datei)\s*:", re.I)


def _drop_prefixed_links(t):
    """Remove [[File:...]] and friends, whose captions can hold nested links."""
    out, i = [], 0
    while True:
        m = _PREFIXED.search(t, i)
        if not m:
            out.append(t[i:])
            break
        out.append(t[i:m.start()])
        depth, j = 0, m.start()
        while j < len(t):
            if t.startswith("[[", j):
                depth += 1
                j += 2
            elif t.startswith("]]", j):
                depth -= 1
                j += 2
                if depth == 0:
                    break
            else:
                j += 1
        i = j
    return "".join(out)


def clean_wikitext(t):
    """Wikipedia source to readable prose; plain text passes through.

    Templates (infoboxes, citation templates, maintenance tags) and tables
    are removed whole, references and comments are dropped, links keep
    their visible text, and headings keep their words. What remains is
    what a reader of the rendered article sees in the running text, which
    is what a retriever would index.
    """
    if not t or ("{{" not in t and "[[" not in t and "<ref" not in t):
        return t
    t = re.sub(r"<!--.*?-->", " ", t, flags=re.S)
    t = re.sub(r"<ref[^>]*?/>", " ", t, flags=re.I)
    t = re.sub(r"<ref[^>]*?>.*?</ref\s*>", " ", t, flags=re.I | re.S)
    t = _drop_balanced(t, "{{", "}}")
    t = _drop_balanced(t, "{|", "|}")
    t = _drop_prefixed_links(t)
    t = re.sub(r"\[\[[^\[\]|]*\|([^\[\]]*)\]\]", r"\1", t)
    t = re.sub(r"\[\[([^\[\]]*)\]\]", r"\1", t)
    t = re.sub(r"\[https?://\S+\s+([^\]]*)\]", r"\1", t)
    t = re.sub(r"\[https?://\S+\]", " ", t)
    t = re.sub(r"'{2,}", "", t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = t.replace("&nbsp;", " ").replace("&ndash;", "-").replace("&mdash;", "-")
    t = re.sub(r"__[A-Z]+__", " ", t)
    t = re.sub(r"^\s*=+\s*(.*?)\s*=+\s*$", r"\1", t, flags=re.M)
    t = re.sub(r"^\s*[*#:;]+\s*", "", t, flags=re.M)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n\n", t)
    return t.strip()


def snippet(text, phrases, lead=800, win=280, cap=1800, clean=True):
    """The page as a retriever would hand it over.

    The opening of the article, plus a window around every mention of the
    given phrases, merged where they overlap and capped. A retriever
    returns the passage that matches the query, not the first six thousand
    characters, so this is both the fairer baseline and a quarter of the
    tokens, which is what makes the large model affordable on CPU.
    """
    if not text:
        return ""
    if clean:
        text = clean_wikitext(text)
    low = text.lower()
    spans = []
    for ph in phrases:
        ph = (ph or "").strip().lower()
        if len(ph) < 4:
            continue
        pat = r"\b" + r"\s+".join(re.escape(w) for w in ph.split()) + r"s?\b"
        for m in re.finditer(pat, low):
            spans.append((max(0, m.start() - win), min(len(text), m.end() + win)))
    spans.sort()
    merged = []
    for a_, b_ in spans:
        if merged and a_ <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b_))
        else:
            merged.append((a_, b_))
    parts = [text[:lead].strip()]
    for a_, b_ in merged:
        a_ = max(a_, lead)
        if b_ > a_:
            parts.append("... " + text[a_:b_].strip() + " ...")
    return "\n".join(parts)[:cap]
