# Human verdicts against the open-ended judge: confusion matrix and agreement reweighted to all judged answers.
import csv, glob, json, collections, sys
A = __import__("os").path.expandvars("${VAGUE_SCRATCH}/ara_ext/eval4")
items = {}
for p in glob.glob(A + "/items_*.jsonl"):
    for l in open(p):
        it = json.loads(l); items[it["id"]] = it
key = {r["audit_id"]: r for r in csv.DictReader(open(A + "/audit/audit_judge_key.csv"))}
c = {r["audit_id"]: r["verdict"].strip().lower() for r in csv.DictReader(open(A + "/audit/filled/judge_c.csv", encoding="utf-8-sig"))}
g = {r["audit_id"]: r["verdict"].strip().lower() for r in csv.DictReader(open(A + "/audit/filled/audit_judge_g.csv", encoding="utf-8-sig"))}
pop = collections.Counter()                     # all judged answers, by (domain, judge verdict)
for p in glob.glob(A + "/judged_answers/*.jsonl"):
    for l in open(p):
        j = json.loads(l)
        if j["id"] in items: pop[(items[j["id"]]["graph"], j["verdict"])] += 1
samp = collections.Counter((items[k["item"]]["graph"], k["verdict"]) for k in key.values())
V = ["correct", "family", "wrong", "declined"]
cm = collections.Counter(); agree_w = tot_w = 0
for i, k in key.items():
    if c.get(i) != g.get(i): continue           # only rows where both annotators agree
    h, jv = c[i], k["verdict"]; s = (items[k["item"]]["graph"], jv)
    cm[(h, jv)] += 1; w = pop[s] / samp[s]; tot_w += w; agree_w += w * (h == jv)
n = sum(cm.values())
print(f"rows where both annotators agree: {n} of {len(key)}")
print("rows = humans, columns = judge model")
print(f"{'':<10}" + "".join(f"{v:>10}" for v in V))
for h in V: print(f"{h:<10}" + "".join(f"{cm[(h, v)]:>10}" for v in V))
print(f"agreement in this balanced sample: {100 * sum(cm[(v, v)] for v in V) / n:.1f}%")
print(f"agreement reweighted to all {sum(pop.values()):,} judged answers: {100 * agree_w / tot_w:.1f}%")
jc = sum(cm[(h, 'correct')] for h in V); hc = sum(cm[('correct', v)] for v in V)
print(f"judge says correct: {jc} rows, humans agree on {cm[('correct', 'correct')]}; humans say correct: {hc} rows, judge agrees on {cm[('correct', 'correct')]}")
print("judged answers by verdict:", dict(collections.Counter(v for (_, v), n in pop.items() for _ in range(n))))

# Answerable ("named") items that an annotator could not resolve: what the notes say.
rc = {r["audit_id"]: r for r in csv.DictReader(open(A + "/audit/filled/resolve_c.csv", encoding="utf-8-sig"))}
rg = {r["audit_id"]: r for r in csv.DictReader(open(A + "/audit/filled/audit_resolve_g.csv", encoding="utf-8-sig"))}
lk = {r["audit_id"]: r for r in csv.DictReader(open(A + "/audit/audit_labels_key.csv"))}
print("\nanswerable items an annotator marked cannot tell:")
for i, k in sorted(lk.items()):
    if k["label"] != "named" or i not in rc: continue
    a1, a2 = rc[i]["passages_answer"].strip(), rg[i]["passages_answer"].strip()
    if "cannot" in (a1 + a2).lower():
        print(f"{i} {k['graph']:<9} c={a1:<12} g={a2:<12} | {rc[i]['note'][:90]} | {rg[i]['note'][:90]}")