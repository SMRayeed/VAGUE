#!/usr/bin/env python3
"""Collect the VAGUE data release from the pipeline's working folders. The sources are only read.

    python3 scripts/collect_data.py --scratch /path/to/hop/output --page-root /path/to/page \\
        --page-items /path/to/dumped/page/questions --out ~/vague_release

What it writes under --out:
    main/ first_hop/ one_hop/ three_hop/ final_hops/ final_hops_one_hop/ large/ large_first_hop/ detector/
    length_padded/ length_trimmed/ page/ page_edit_category/ page_edit_removed/      the benchmark, one JSONL per split
    audit/        the two annotators' sheets and their key
    pipeline/     the working files as the code wrote them: questions before and after the option check, every
                  model's answers, agent runs, detector predictions, the page experiments' answer files
    results/      the report files the paper's numbers are read from
    README.md  MANIFEST.json

The benchmark files use the paper's terms and leave out the pipeline's caches. Everything under pipeline/ is a
plain copy. Add --identity name1,name2 to check for strings that must not appear in the release.
"""
import argparse, collections, csv, glob, hashlib, json, os, re, shutil, sys

STATE = {"named": "specified", "family": "underspecified", "silent": "unspecified"}
SHEET_STATE = dict(STATE, **{"entity-level": "specified", "category-level": "underspecified", "absent": "unspecified",
                             "entity": "specified", "category": "underspecified"})
RENAME = {"graph": "domain", "nei": "decline_option", "family_1": "category_1", "family_2": "category_2",
          "open_family": "open_category"}
STATE_FIELDS = ("state_1", "state_2", "state_3", "label")
DROP = {"agent", "agent_trace", "rag", "rag_dense", "rag_iter", "robust", "resolve", "resolve_n", "resolve_gold",
        "candidates_1", "candidates_2", "reverse_1", "reverse_2", "pad", "trim", "tier", "onehop", "threehop",
        "kind", "split"}
SPLIT = {"train": "train", "dev": "validation", "test": "test"}
EXPECT = {"main": 3097, "first_hop": 808, "one_hop": 3097, "three_hop": 570, "final_hops": 401,
          "final_hops_one_hop": 401, "large": 10937, "large_first_hop": 2185, "detector_large": 13122,
          "detector_eval": 3905, "length_padded": 890, "length_trimmed": 621, "flagged": 101,
          "page": 1756, "page_edit_category": 412, "page_edit_removed": 573}
# main questions by (first hop, second hop), as in the paper's table of all nine combinations
CELLS = {("specified", "specified"): 575, ("specified", "underspecified"): 510, ("specified", "unspecified"): 318,
         ("underspecified", "specified"): 306, ("underspecified", "underspecified"): 175,
         ("underspecified", "unspecified"): 318, ("unspecified", "specified"): 319,
         ("unspecified", "underspecified"): 258, ("unspecified", "unspecified"): 318}
IDENTITY = ["/users/", "/home/", "/fs/scratch"]   # more with --identity
PAGE_STATE = {"named": "specified", "category": "underspecified", "silent": "unspecified"}
PAGE_SETS = {"none": ("page", "clean"), "to_family": ("page_edit_category", "edit_family"), "remove": ("page_edit_removed", "edit_remove")}
PAGE_GROUPS = {("primekg", "specified"): 300, ("primekg", "underspecified"): 256, ("primekg", "unspecified"): 300,
               ("globi", "specified"): 300, ("globi", "underspecified"): 300, ("globi", "unspecified"): 300}
PRIMEKG_RELATIONS = {"indication", "contraindication", "off-label use", "treats", "palliates"}
LETTERS = "ABCDEFGHIJ"
FREE_ASK = ("Answer with the name of one disease only. If the passage does "
            "not tell you which one, answer \"Not enough information to tell\".")
PAGE_MODELS = ["Qwen2.5-7B-Instruct", "Qwen2.5-14B-Instruct", "Qwen3-VL-8B-Instruct", "Qwen3-VL-32B-Instruct",
               "gemma-3-12b-it", "gemma-3-27b-it", "InternVL3_5-8B-HF", "Mistral-Small-3.1-24B-Instruct-2503",
               "Llama-3.2-11B-Vision-Instruct", "Llama-3.3-70B-Instruct", "Qwen2.5-72B-Instruct", "InternVL3-78B-hf"]
# plain copies into pipeline/, as paths under --scratch
MIRROR = ["eval4/items_*.jsonl", "eval4/option_check/items_clean/*.jsonl", "eval4/option_check/flags.csv",
          "eval4/flagged/flags.csv", "eval4/onehop/items_onehop.jsonl", "eval4/threehop/*.jsonl",
          "eval4/length_control/*.jsonl", "large/final/items_*.jsonl", "detect/eval.jsonl", "detect/large.jsonl"]
ANSWERS = ["eval4/answers", "eval4/answers_big", "eval4/answers_onehop", "eval4/answers_scores",
           "eval4/answers_final_hops", "eval4/answers_final_hops_onehop", "eval4/answers_threehop_large",
           "eval4/answers_pad", "eval4/answers_trim", "eval4/answers_reason", "eval4/agent", "eval4/judged_answers",
           "eval4/api_batch/answers", "eval4/api_onehop/answers",
           "large/answers", "detect/pred"]
MIRROR_IF_THERE = ["eval4/audit/*.csv", "eval4/audit/*.jsonl", "eval4/audit/filled/*.csv",
                   "eval4/audit/relation/*.csv", "eval4/audit/relation/*.jsonl", "eval4/audit/relation/filled/*.csv"]
REPORTS = ["eval4/*.txt", "eval4/audit/*.txt", "eval4/audit/relation/*.txt", "eval4/answers_big/*.txt", "eval4/api_batch/*.txt", "eval4/api_onehop/*.txt", "eval4/agent/*.txt",
           "eval4/answers_reason/*.txt", "eval4/clean/*.txt", "eval4/option_check/*.txt", "eval4/onehop/*.txt", "eval4/threehop/*.txt",
           "eval4/length_control/*.txt", "eval4/audit_human/*.txt", "detect/*.txt", "large/*.txt"]
PAGE_REPORTS = ["results/vp/summary.txt", "results/vp/abstain_*_main.txt", "results/vp/abstain_*_big.txt",
                "results/vp/granularity_main.txt", "results/vp/granularity_big.txt",
                "results/vp/granularity_answers_main.csv", "results/vp/granularity_answers_big.csv",
                "results/ext/*.txt", "results/ext/*.csv"]
PAGE_EXTRA = {"work": ["me_bal_union.csv", "family_picks_*.csv", "picks_*.csv", "recover_*_clean.csv",
                       "families_sapbert.jsonl", "candidate_prefetch_*.csv"],
              "globi/work": ["globi_tiers.csv"]}
KEYLIKE = re.compile(r"sk-[A-Za-z0-9_-]{24,}|hf_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,}")
TEXT_EXT = (".jsonl", ".json", ".csv", ".txt", ".md", ".tsv")

problems, waiting, written = [], [], collections.OrderedDict()


def read(path):
    """(raw line, record) for every JSON object in a JSONL file."""
    out = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                problems.append(f"unreadable line in {path}")
                continue
            if isinstance(rec, dict):
                out.append((line if line.endswith("\n") else line + "\n", rec))
    return out


def hop1(path):
    return "hop1" in os.path.basename(path)


def clean(rec, flags=None):
    out = collections.OrderedDict()
    if "id" in rec:
        out["id"] = rec["id"]
    for k, v in rec.items():
        if k in DROP or k == "id":
            continue
        if k in STATE_FIELDS:
            if v not in STATE:
                problems.append(f"unknown state value {v!r} in field {k}")
            v = STATE.get(v, v)
        out[RENAME.get(k, k)] = v
    if flags is not None:
        out["flags"] = flags.get(str(rec.get("id")), "")
    return out


def note(path, n, out):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    written[os.path.relpath(path, out)] = {"records": n, "bytes": os.path.getsize(path), "sha256": h.hexdigest()}


def write_clean(out, rel, recs):
    recs = sorted(recs, key=lambda r: str(r.get("id")))
    keys = []
    for r in recs:
        for k in r:
            if k not in keys:
                keys.append(k)
    path = os.path.join(out, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps({k: r.get(k) for k in keys}, ensure_ascii=False) + "\n")
    note(path, len(recs), out)
    return keys


def write_raw(out, rel, raws):
    path = os.path.join(out, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(raws)
    note(path, len(raws), out)


def page_prompt(it, cond):
    """The prompt abstain_probe.py builds; its SHA-1 is part of every key in the answer caches."""
    lines = [f"{LETTERS[i]}. {o}" for i, o in enumerate(it["opts"])]
    body = f"Question: {it['question']}\nOptions:\n" + "\n".join(lines) + "\nAnswer with the letter of one option only."
    return f"Passage:\n{it['passage']}\n\n{body}" if cond == "passage" else body


def page_key(it, cond):
    return f"{it['id']}||{cond}||{hashlib.sha1(page_prompt(it, cond).encode('utf-8')).hexdigest()[:12]}"


def collect_page(a, out):
    print("== VAGUE-Page")
    got, page_items = collections.defaultdict(list), {}
    for p in sorted(glob.glob(os.path.join(a.page_items, "*__*.jsonl"))):
        edit = os.path.splitext(os.path.basename(p))[0].rsplit("__", 1)[1]
        if edit not in PAGE_SETS:
            problems.append(f"unknown edit in {p}"); continue
        rows = read(p)
        if not rows:
            continue
        domain = "primekg" if rows[0][1]["rel"] in PRIMEKG_RELATIONS else "globi"
        name, tag = PAGE_SETS[edit]
        write_raw(out, f"pipeline/page/questions/{domain}_{tag}.jsonl", [raw for raw, _ in rows])
        page_items[(domain, tag)] = {r["id"]: r for _, r in rows}
        work = os.path.join(a.page_root, "work" if domain == "primekg" else "globi/work")
        caches = {}
        for c in sorted(glob.glob(os.path.join(work, f"abstain_*_{tag}.csv.cache.jsonl"))):
            keys = set()
            with open(c, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    try:
                        keys.add(json.loads(line)[0])
                    except Exception:
                        pass
            caches[os.path.basename(c)[len("abstain_"):-len(f"_{tag}.csv.cache.jsonl")]] = keys
        conds = ("passage", "closed") if edit == "none" else ("passage",)
        want = [page_key(r, c) for _, r in rows for c in conds]
        anywhere = set().union(*caches.values()) if caches else set()
        missing = sum(1 for k in want if k not in anywhere)
        full = sorted(m for m, keys in caches.items() if all(k in keys for k in want))
        print(f"  {domain} {name}: {len(rows):,} questions; prompts found in the answer caches: {len(want) - missing:,} of {len(want):,}; "
              f"models whose cache holds every prompt: {len(full)} of {len(caches)}")
        part = sorted(set(caches) - set(full))
        if part:
            print("      not complete for: " + ", ".join(part))
        if missing or not caches:
            problems.append(f"page, {domain} {name}: {missing:,} of {len(want):,} rebuilt prompts are in no answer cache, so they are not the prompts the models answered")
        for _, r in rows:
            rec = collections.OrderedDict([
                ("id", r["id"]), ("domain", domain), ("relation", r["rel"]), ("source", r["src"]), ("target", r["tgt"]),
                ("question", r["question"]), ("options", r["opts"]), ("answer", LETTERS[r["gold"]]),
                ("decline_option", LETTERS[r["nota"]]), ("passage", r["passage"]),
                ("state", PAGE_STATE.get(r["band"], r["band"])), ("tier", r["tier"]),
                ("target_names", r.get("names", [])), ("category_names", r.get("fam", [])), ("n_sibling", r["n_sibling"])])
            if edit != "none":
                rec["category_used"] = r.get("family_used", "")
            got[name].append(rec)
    for name, _ in PAGE_SETS.values():
        write_clean(out, f"{name}/test.jsonl", got.get(name, [])); check(name, len(got.get(name, [])))
    groups = collections.Counter((r["domain"], r["state"]) for r in got.get("page", []))
    print("      page by domain and state: " + ", ".join(f"{d} {s} {n}" for (d, s), n in sorted(groups.items())))
    if EXPECT:
        for k, want_n in PAGE_GROUPS.items():
            if groups.get(k, 0) != want_n:
                problems.append(f"page, {k[0]} {k[1]}: {groups.get(k, 0)} questions, expected {want_n}")
    return page_items


def count_records(path):
    with open(path, "rb") as fh:
        n = sum(1 for _ in fh)
    return n - 1 if path.endswith(".csv") and n else n


def copy_plain(out, src, rel):
    dst = os.path.join(out, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst)
    note(dst, count_records(dst), out)


def copy_report(out, src, rel, roots):
    """A report file with the folders of this machine written as variables."""
    with open(src, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    for old, new in roots:
        text = text.replace(old, new)
    dst = os.path.join(out, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w", encoding="utf-8") as fh:
        fh.write(text)
    note(dst, text.count("\n"), out)


def free_key(it, cond):
    body = f"Question: {it['question']}\n{FREE_ASK}"
    p = f"Passage:\n{it['passage']}\n\n{body}" if cond == "passage" else body
    return f"{it['id']}||{cond}||free||{hashlib.sha1(p.encode('utf-8')).hexdigest()[:12]}"


def cache_keys(path):
    keys = set()
    if os.path.isfile(path):
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    keys.add(json.loads(line)[0])
                except Exception:
                    pass
    return keys


def csv_rows(path):
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        return list(csv.DictReader(fh))


def collect_page_answers(a, out, items):
    """The page experiments' answer files for the twelve models, each checked against the released questions."""
    print("== VAGUE-Page answers")
    for domain, sub in (("primekg", "work"), ("globi", "globi/work")):
        work = os.path.join(a.page_root, sub)
        for tag in ("clean", "edit_family", "edit_remove"):
            its = items.get((domain, tag), {})
            conds = ("passage", "closed") if tag == "clean" else ("passage",)
            ok, stale, missing = 0, [], []
            for m in PAGE_MODELS:
                p = os.path.join(work, f"abstain_{m}_{tag}.csv")
                if not os.path.isfile(p):
                    missing.append(m); continue
                rows, keys = csv_rows(p), cache_keys(p + ".cache.jsonl")
                good = sum(1 for r in rows if r["id"] in its and page_key(its[r["id"]], r["condition"]) in keys)
                if good == len(rows) == len(its) * len(conds):
                    ok += 1
                else:
                    stale.append(f"{m} ({good:,} of {len(its) * len(conds):,})")
                copy_plain(out, p, f"pipeline/page/{sub}/abstain_{m}_{tag}.csv")
            print(f"  {domain} {tag}: {ok} of {len(PAGE_MODELS)} models answered exactly the released questions"
                  + (f"; missing: {', '.join(missing)}" if missing else ""))
            if stale:
                print("      answered other prompts: " + "; ".join(stale))
                problems.append(f"page answers, {domain} {tag}: {'; '.join(stale)} answered prompts that are not the released ones")
            if missing:
                problems.append(f"page answers, {domain} {tag}: no answer file for {', '.join(missing)}")
        if domain == "primekg":
            its = items.get((domain, "clean"), {})
            sets, stale, missing = {}, [], []
            for m in PAGE_MODELS:
                p = os.path.join(work, f"freetext_full_{m}.csv")
                if not os.path.isfile(p):
                    missing.append(m); continue
                rows, keys = csv_rows(p), cache_keys(p + ".cache.jsonl")
                good = sum(1 for r in rows if r["id"] in its and free_key(its[r["id"]], r["condition"]) in keys)
                if good != len(rows):
                    stale.append(f"{m} ({good:,} of {len(rows):,})")
                sets[m] = frozenset((r["id"], r["condition"]) for r in rows)
                copy_plain(out, p, f"pipeline/page/{sub}/freetext_full_{m}.csv")
            same = len(set(sets.values())) <= 1
            print(f"  primekg open-ended: {len(sets)} models, {len(next(iter(sets.values()), ())):,} answers each"
                  + ("" if same else "; THE MODELS DID NOT GET THE SAME QUESTIONS")
                  + (f"; missing: {', '.join(missing)}" if missing else ""))
            if stale:
                print("      answered other prompts: " + "; ".join(stale))
                problems.append(f"page open-ended answers: {'; '.join(stale)} answered prompts that are not the released ones")
            if not same:
                by = collections.Counter(sets.values())
                odd = [m for m, v in sets.items() if v != by.most_common(1)[0][0]]
                problems.append(f"page open-ended answers: {', '.join(odd)} were asked a different set of questions")
            if missing:
                problems.append(f"page open-ended answers: no answer file for {', '.join(missing)}")
        n = 0
        for pat in PAGE_EXTRA[sub]:
            for p in sorted(glob.glob(os.path.join(work, pat))):
                copy_plain(out, p, f"pipeline/page/{sub}/{os.path.basename(p)}"); n += 1
        print(f"  {domain}: {n} further files (page states of every measured fact" + (", hand-off files)" if sub == "work" else ")"))


def check(name, got, want=None):
    want = EXPECT.get(name) if want is None else want
    ok = want is None or got == want
    print(f"  {'ok ' if ok else 'NO '} {name:<22} {got:>7,}" + ("" if want is None else f"   expected {want:,}"))
    if not ok:
        problems.append(f"{name}: {got:,} records, expected {want:,}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default=os.environ.get("VAGUE_SCRATCH"), help="the pipeline's output folder; default $VAGUE_SCRATCH")
    ap.add_argument("--identity", default="", help="comma-separated strings that must not appear in the release, such as user names")
    ap.add_argument("--out", required=True)
    ap.add_argument("--card", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "hf", "README.md"))
    ap.add_argument("--page-items", default="", help="folder written by abstain_probe.py --dump-items")
    ap.add_argument("--page-root", default="", help="the page experiments' folder, which holds work/ and globi/work/")
    ap.add_argument("--no-expect", action="store_true", help="skip the count checks (for a trial on other data)")
    a = ap.parse_args()
    if a.no_expect:
        EXPECT.clear(); CELLS.clear()
    if not a.scratch:
        sys.exit("give --scratch or set VAGUE_SCRATCH")
    IDENTITY.extend(x for x in a.identity.split(",") if x)
    S, out = a.scratch, os.path.abspath(os.path.expanduser(a.out))
    E = os.path.join(S, "eval4")
    if os.path.exists(out) and os.listdir(out):
        sys.exit(f"{out} is not empty; give a new folder or remove it first")
    os.makedirs(out, exist_ok=True)

    # ---- the cleaned evaluation set
    pre = {os.path.basename(p): read(p) for p in sorted(glob.glob(f"{E}/items_*.jsonl"))}
    pre_by_id = {str(r["id"]): r for rows in pre.values() for _, r in rows}
    n_pre = sum(len(v) for v in pre.values())
    onehop = read(f"{E}/onehop/items_onehop.jsonl")
    onehop_ids = {str(r["id"]) for _, r in onehop}
    cl = {os.path.basename(p): read(p) for p in sorted(glob.glob(f"{E}/option_check/items_clean/*.jsonl"))}
    n_cl_main = sum(len(v) for k, v in cl.items() if not hop1(k))
    n_cl_hop1 = sum(len(v) for k, v in cl.items() if hop1(k))
    print("== evaluation set")
    print(f"  before the option check: {n_pre:,} questions in {len(pre)} files")
    use_clean = bool(cl) and (a.no_expect or (n_cl_main == EXPECT["main"] and n_cl_hop1 == EXPECT["first_hop"]))
    if use_clean:
        src, where = cl, "eval4/option_check/items_clean"
    else:
        keep = set(onehop_ids)
        scored = sorted(glob.glob(f"{E}/answers_scores/*.jsonl"))
        if scored:
            keep |= {str(r.get("id")) for _, r in read(scored[0])}
        src = {k: [(raw, r) for raw, r in v if str(r["id"]) in keep] for k, v in pre.items()}
        where = "eval4/items_*.jsonl limited to the ids of the one-hop file and of answers_scores"
        print(f"  option_check/items_clean holds {n_cl_main:,} main and {n_cl_hop1:,} first-hop questions; not used")
    print(f"  cleaned set taken from: {where}")
    main_rows = [x for k, v in src.items() if not hop1(k) for x in v]
    hop1_rows = [x for k, v in src.items() if hop1(k) for x in v]
    main_ids = {str(r["id"]) for _, r in main_rows}
    bench_ids = main_ids | {str(r["id"]) for _, r in hop1_rows}
    changed = sum(1 for _, r in main_rows + hop1_rows if pre_by_id.get(str(r["id"])) != r)
    print(f"  removed by the option check: {n_pre - len(bench_ids):,}; kept questions that differ from eval4/items_*: {changed:,}")
    if main_ids != onehop_ids:
        problems.append(f"main ids and one-hop ids differ: {len(main_ids - onehop_ids)} only in main, {len(onehop_ids - main_ids)} only in one-hop")

    flags = {}
    fp = f"{E}/flagged/flags.csv"
    if os.path.isfile(fp):
        with open(fp, newline="", encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh):
                flags[str(row.get("item", ""))] = (row.get("flags") or "").strip()
    else:
        problems.append("eval4/flagged/flags.csv not found; the flags field is empty")

    print("== benchmark files")
    m = [clean(r, flags) for _, r in main_rows]
    write_clean(out, "main/test.jsonl", m); check("main", len(m))
    h = [clean(r, flags) for _, r in hop1_rows]
    write_clean(out, "first_hop/test.jsonl", h); check("first_hop", len(h))
    o = [clean(r, flags) for _, r in onehop]
    write_clean(out, "one_hop/test.jsonl", o); check("one_hop", len(o))
    check("flagged", sum(1 for r in m + h if r["flags"]))
    cells = collections.Counter((r.get("state_1"), r.get("state_2")) for r in m)
    for k, want in CELLS.items():
        if cells.get(k, 0) != want:
            problems.append(f"main, first hop {k[0]} and second hop {k[1]}: {cells.get(k, 0)} questions, the paper's table has {want}")
    print("  main questions by first hop (rows) and second hop (columns): specified, underspecified, unspecified")
    for s1 in STATE.values():
        print(f"      {s1:<15}" + "".join(f"{cells.get((s1, s2), 0):>7,}" for s2 in STATE.values()))

    extra_ids = set()
    for name, f in (("three_hop", "items_threehop_large.jsonl"), ("final_hops", "items_final_hops.jsonl"),
                    ("final_hops_one_hop", "items_final_hops_onehop.jsonl")):
        p = f"{E}/threehop/{f}"
        if not os.path.isfile(p):
            problems.append(f"missing {p}"); continue
        rows = read(p)
        extra_ids |= {str(r.get("id")) for _, r in rows}
        write_clean(out, f"{name}/test.jsonl", [clean(r) for _, r in rows]); check(name, len(rows))

    for name, f in (("length_padded", "items_pad.jsonl"), ("length_trimmed", "items_trim.jsonl")):
        p = f"{E}/length_control/{f}"
        if not os.path.isfile(p):
            problems.append(f"missing {p}"); continue
        rows = [x for x in read(p) if str(x[1].get("id")) in main_ids]
        write_clean(out, f"{name}/test.jsonl", [clean(r) for _, r in rows]); check(name, len(rows))

    # ---- VAGUE-Large and the detector examples
    by = collections.defaultdict(list)
    for p in sorted(glob.glob(f"{S}/large/final/items_*.jsonl")):
        rows = read(p)
        for _, r in rows:
            by[("large_first_hop" if hop1(p) else "large", SPLIT.get(r.get("split"), str(r.get("split"))))].append(clean(r))
    for name in ("large", "large_first_hop"):
        for sp in ("train", "validation", "test"):
            write_clean(out, f"{name}/{sp}.jsonl", by.get((name, sp), []))
        check(name, sum(len(v) for (n, _), v in by.items() if n == name))
        odd = [sp for (n, sp) in by if n == name and sp not in SPLIT.values()]
        if odd:
            problems.append(f"{name}: questions with split {odd}")
    print("      splits: " + ", ".join(f"{n} {sp} {len(v):,}" for (n, sp), v in sorted(by.items())))

    p = f"{S}/detect/large.jsonl"
    if os.path.isfile(p):
        rows = read(p)
        for sp_old, sp in SPLIT.items():
            write_clean(out, f"detector/{sp}.jsonl", [clean(r) for _, r in rows if r.get("split") == sp_old])
        check("detector_large", len(rows))
    else:
        problems.append(f"missing {p}")
    p = f"{S}/detect/eval.jsonl"
    if os.path.isfile(p):
        rows = [x for x in read(p) if str(x[1].get("item")) in bench_ids]
        write_clean(out, "detector/eval.jsonl", [clean(r) for _, r in rows]); check("detector_eval", len(rows))
    else:
        problems.append(f"missing {p}")

    if a.page_items and a.page_root:
        collect_page_answers(a, out, collect_page(a, out))
    else:
        problems.append("VAGUE-Page not collected: give --page-items and --page-root")

    # ---- the human audit
    print("== audit")
    A = f"{E}/audit_human"
    people = sorted({os.path.splitext(f)[0].rsplit("_", 1)[1] for f in os.listdir(f"{A}/filled")} if os.path.isdir(f"{A}/filled") else [])
    jobs = [(f"{A}/filled/audit_{kind}_{who}.csv", f"audit/{kind}_annotator_{i}.csv")
            for i, who in enumerate(people, 1) for kind in ("labels", "resolve")]
    jobs.append((f"{A}/audit_labels_key.csv", "audit/key.csv"))
    for srcp, rel in jobs:
        if not os.path.isfile(srcp):
            problems.append(f"missing {srcp}"); continue
        with open(srcp, newline="", encoding="utf-8", errors="replace") as fh:
            rows = list(csv.reader(fh))
        head, body = rows[0], rows[1:]
        cols = [i for i, c in enumerate(head) if c.strip().lower() in ("hop1_state", "hop2_state")]
        seen = collections.Counter()
        for row in body:
            for i in cols:
                if i < len(row):
                    row[i] = SHEET_STATE.get(row[i].strip().lower(), row[i])
                    seen[row[i]] += 1
        notes = sum(1 for row in body for i, c in enumerate(head) if c.strip().lower() == "note" and i < len(row) and row[i].strip())
        dst = os.path.join(out, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows([head] + body)
        note(dst, len(body), out)
        print(f"  {rel}: {len(body)} rows, {notes} with a note" + (f"; states: {dict(seen)}" if seen else ""))

    # ---- the working files, answers and reports
    print("== pipeline/: questions as the code reads them")
    for pat in MIRROR:
        files = sorted(glob.glob(os.path.join(S, pat)))
        for p in files:
            copy_plain(out, p, "pipeline/" + os.path.relpath(p, S))
        if not files:
            problems.append(f"nothing matches {pat}")
    for pat in MIRROR_IF_THERE:
        files = sorted(glob.glob(os.path.join(S, pat)))
        for p in files:
            copy_plain(out, p, "pipeline/" + os.path.relpath(p, S))
        if not files:
            waiting.append(f"nothing matches {pat}")
    print(f"  {sum(1 for k in written if k.startswith('pipeline/') and not k.startswith('pipeline/page/')):,} files")
    print("== pipeline/: model answers (files, answers; models that answered all 3,097 main questions with both passages)")
    for d in ANSWERS:
        files = [p for p in sorted(glob.glob(os.path.join(S, d, "*"))) if os.path.isfile(p) and p.endswith(TEXT_EXT[:3])]
        if not files:
            waiting.append(f"no answer files in {d}"); continue
        n, full, short = 0, 0, []
        for p in files:
            copy_plain(out, p, "pipeline/" + os.path.relpath(p, S))
            n += written["pipeline/" + os.path.relpath(p, S)]["records"]
            if d in ("eval4/answers", "eval4/answers_big", "eval4/api_batch/answers"):
                got_ids = {str(r.get("id")) for _, r in read(p) if r.get("cond") == "p12" and (r.get("pick") or r.get("reply"))}
                if len(got_ids & main_ids) == len(main_ids):
                    full += 1
                else:
                    short.append(f"{os.path.basename(p)} ({len(got_ids & main_ids):,})")
        extra = "" if d not in ("eval4/answers", "eval4/answers_big", "eval4/api_batch/answers") else f"   complete: {full} of {len(files)}"
        print(f"  {d:<36}{len(files):>4} files {n:>10,}{extra}")
        if short:
            print("      not complete: " + ", ".join(short))
            waiting.append(f"{d}: incomplete on the main questions: {', '.join(short)}")
    roots = sorted([(os.path.abspath(S), "$ARA_ROOT"), (os.path.dirname(os.path.abspath(S)), "$VAGUE_SCRATCH"),
                    (os.path.abspath(a.page_root) if a.page_root else "\0", "$VAGUE_ROOT/page"),
                    (os.path.expanduser("~"), "~")], key=lambda x: -len(x[0])) + [("CLADE", "VAGUE-Page")]
    print("== results/: the report files")
    n = 0
    for pat in REPORTS:
        files = [p for p in sorted(glob.glob(os.path.join(S, pat))) if os.path.getsize(p) < 3 << 20]
        for p in files:
            copy_report(out, p, "results/hop/" + os.path.relpath(p, os.path.join(S, "eval4") if "/eval4/" in p else S), roots); n += 1
        if not files:
            waiting.append(f"no report matches {pat}")
    if a.page_root:
        for pat in PAGE_REPORTS:
            files = sorted(glob.glob(os.path.join(a.page_root, pat)))
            for p in files:
                rel = "results/page/" + os.path.relpath(p, os.path.join(a.page_root, "results"))
                (copy_report(out, p, rel, roots) if p.endswith(".txt") else copy_plain(out, p, rel)); n += 1
            if not files:
                waiting.append(f"no page report matches {pat}")
    print(f"  {n} files")

    # ---- card, identity strings, manifest
    if os.path.isfile(a.card):
        shutil.copy(a.card, os.path.join(out, "README.md"))
    else:
        problems.append(f"dataset card not found at {a.card}")
    hits, keyhits = collections.Counter(), collections.Counter()
    pat = re.compile("|".join(re.escape(x) for x in IDENTITY))
    for rel in written:
        if not rel.endswith(TEXT_EXT):
            continue
        with open(os.path.join(out, rel), encoding="utf-8", errors="replace") as fh:
            for line in fh:
                for m in set(pat.findall(line)):
                    hits[(m, rel)] += 1
                if "sk-" in line or "hf_" in line or "AKIA" in line or "AIza" in line:
                    if KEYLIKE.search(line):
                        keyhits[rel] += 1
    print("== strings that identify the authors, the earlier project names, or look like an API key")
    if not hits and not keyhits:
        print("  none found")
    for (x, rel), n in sorted(hits.items()):
        print(f"  {x!r}: {n:,} lines in {rel}")
    for rel, n in sorted(keyhits.items()):
        print(f"  KEY-LIKE STRING: {n:,} lines in {rel}")
    if hits:
        problems.append("identifying strings found in the release (listed above)")
    if keyhits:
        problems.append("strings that look like API keys found in the release (listed above); do not upload, and do not paste those lines anywhere")
    with open(os.path.join(out, "MANIFEST.json"), "w") as fh:
        json.dump(written, fh, indent=1)
    mb = sum(v["bytes"] for v in written.values()) / 1048576
    print(f"== {len(written)} files, {mb:,.0f} MB, in {out}")
    if waiting:
        print("\nnot there yet (the release is complete without them only if the paper does not use them):")
        for x in dict.fromkeys(waiting):
            print("  - " + x)
    if problems:
        print("\nNOT READY TO UPLOAD:")
        for x in dict.fromkeys(problems):
            print("  - " + x)
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
