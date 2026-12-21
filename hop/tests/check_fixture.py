#!/usr/bin/env python3
"""Compare the census on the fixture with the states the fixture's pages were written to have.

    python3 tests/check_fixture.py --root /the/fixture/dir
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--results", default="", help="default: <root>/results/fixture")
a = ap.parse_args()
res = a.results or os.path.join(a.root, "results", "fixture")
truth = {(int(r["hop"]), r["source"], r["target"]): r["state"] for r in csv.DictReader(open(os.path.join(a.root, "truth.csv")))}
edges = list(csv.DictReader(open(os.path.join(res, "census_edges.csv"))))
chains = list(csv.DictReader(open(os.path.join(res, "census_chains.csv"))))
traps = json.load(open(os.path.join(a.root, "traps.json")))

wrong = [(e["hop"], e["source"], e["target"], truth[(int(e["hop"]), e["source"], e["target"])], e["state"])
         for e in edges if truth[(int(e["hop"]), e["source"], e["target"])] != e["state"]]
assert edges, "no edges measured"
assert not wrong, f"{len(wrong)} of {len(edges)} states differ from the fixture, e.g. {wrong[:5]}"
# the VAGUE-Page rule on raw source must see the infobox-only names that the cleaned text does not
raw_named = sum(1 for e in edges if e["state"] == "silent" and int(e["tier_page"]) <= 2)
assert raw_named > 0, "expected some names that exist only in page markup"
fam = [e for e in edges if e["state"] == "family"]
assert all(e["family"] and int(e["family_size"]) >= 2 for e in fam), "a family edge lacks its family or list"
cells = Counter((c["state_1"], c["state_2"]) for c in chains)
for cell in (("named", "named"), ("named", "family"), ("family", "named"), ("family", "family")):
    assert cells[cell] > 0, f"no chain in cell {cell}"
assert any(c["reverse_1"] == "1" for c in chains), "reverse evidence never found"
assert any(c["one_path"] == "0" for c in chains) and any(c["buildable"] == "1" for c in chains)
tf = [e for e in edges if e["target"] == traps["trap_family"]]
print(f"fixture check passed: {len(edges)} edges all match their written state; {raw_named} names found only in "
      f"markup by the raw rule; {len(chains)} chains; cells {dict(cells)}; "
      f"{len(tf)} edges on the redirect trap, states {dict(Counter(e['state'] for e in tf))}")
for f in ("census.txt",):
    assert os.path.getsize(os.path.join(res, f)) > 0, f
sys.exit(0)
