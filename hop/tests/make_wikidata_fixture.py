#!/usr/bin/env python3
"""A tiny made-up Wikidata (N-Triples) plus Wikipedia pages for it, to test prep_wikidata.py and the census on
its output with no network.   python3 tests/make_wikidata_fixture.py --root DIR"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import name_tiers as nt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
a = ap.parse_args()
rng = random.Random(0)
E_, P_ = "http://www.wikidata.org/entity/", "http://www.wikidata.org/prop/direct/"
SYL = ["ba", "co", "du", "fe", "gi", "ha", "ju", "ke", "lo", "mi", "nu", "pa", "ri", "so", "tu", "ve"]
trip, title, n = [], {}, [0]


def ent(kind, page=True):
    n[0] += 1
    q = f"Q{n[0]}"
    name = "".join(rng.choice(SYL) for _ in range(4)).capitalize() + " " + kind
    trip.append(f'<{E_}{q}> <http://www.w3.org/2000/01/rdf-schema#label> "{name}"@en .')
    if page:
        art = f"<https://en.wikipedia.org/wiki/{q}>"
        trip.append(f"{art} <http://schema.org/about> <{E_}{q}> .")
        trip.append(f"{art} <http://schema.org/isPartOf> <https://en.wikipedia.org/> .")
        trip.append(f'{art} <http://schema.org/name> "{name}"@en .')
        title[q] = name
    return q


def link(s, p, o):
    trip.append(f"<{E_}{s}> <{P_}{p}> <{E_}{o}> .")


countries = [ent("land") for _ in range(3)]
regions = [(ent("region"), rng.choice(countries)) for _ in range(8)]
towns = []
for r, c in regions:
    link(r, "P17", c)
    for _ in range(7):
        t = ent("town", page=rng.random() < 0.9)
        link(t, "P131", r)
        link(t, "P17", c)
        towns.append((t, r))
bands = [ent("band") for _ in range(10)]
directors = []
for _ in range(60):
    d = ent("director")
    link(d, "P19", rng.choice(towns)[0])
    if rng.random() < 0.6:
        link(d, "P463", rng.choice(bands))
    directors.append(d)
films = []
for _ in range(200):
    f = ent("film", page=rng.random() < 0.85)
    for d in rng.sample(directors, rng.choice([1, 1, 2])):
        link(f, "P57", d)
    films.append(f)
fam, born = {}, {}
for line in trip:
    if f"{P_}P131>" in line:
        fam[line.split(">")[0].rsplit("/", 1)[1]] = line.split("<")[3].rsplit("/", 1)[1].rstrip("> .")
    if f"{P_}P19>" in line:
        born[line.split(">")[0].rsplit("/", 1)[1]] = line.split("<")[3].rsplit("/", 1)[1].rstrip("> .")
    if f"{P_}P463>" in line:
        fam[line.split(">")[0].rsplit("/", 1)[1]] = line.split("<")[3].rsplit("/", 1)[1].rstrip("> .")
os.makedirs(a.root, exist_ok=True)
open(os.path.join(a.root, "wikidata.nt"), "w").write("\n".join(trip) + "\n")
wiki, names = os.path.join(a.root, "cache", "wiki"), os.path.join(a.root, "cache", "names")
FILL = "This entry has been described in several places and its details are discussed at length. " * 45
dirs_of = {}
for line in trip:
    if f"{P_}P57>" in line:
        dirs_of.setdefault(line.split(">")[0].rsplit("/", 1)[1], []).append(line.split("<")[3].rsplit("/", 1)[1].rstrip("> ."))


def say(target):
    u = rng.random()
    if u < 0.4:
        return f"It is connected with {title.get(target, 'something')}. "
    if u < 0.7 and target in fam:
        return f"It is connected with someone or somewhere from {title[fam[target]]}. "
    return ""


for f, ds in dirs_of.items():
    if f in title:
        nt.write_article(wiki, title[f], f"'''{title[f]}''' is a film. " + "".join(say(d) for d in ds) + FILL)
for d in directors:
    nt.write_article(wiki, title[d], f"'''{title[d]}''' is a director. " + say(born[d]) + FILL)
for q, t in title.items():
    nt.write_names(names, "redir", t, {"synonyms": [], "vernacular": [], "ancestors": []})
    nt.write_names(names, "final", t, {"final": t})
print(f"wikidata fixture: {len(trip)} triples, {len(title)} pages")
