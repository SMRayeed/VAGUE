"""Extension domains drawn from Wikidata, in the layout of wikidata_chains.py: corporate ownership, scholarly
lineage, and chemistry. prep_wikidata.py --chain-set <name> samples one set into its own work folder.

Chain ids are new (corp1, sch1, chem1 ...), so their questions never clash with the main Wikidata domain.
Types repeat the main ones where they are the same thing (org, person, place) and add their own families:
an industry's broader industry, a field's broader field, a protein's family, a GO term's parent, a disease's
broader disease, a chemical role's broader role.
"""
from wikidata_chains import TYPES as BASE

T = dict(BASE)
T.update({
    "industry": [("P279", True)],                       # subclass of: oil refining -> petroleum industry
    "product":  [("P279", True)],
    "field":    [("P279", True), ("P361", True)],       # subclass of / part of: topology -> geometry -> mathematics
    "compound": [("P279", True)],                       # chemical class
    "protein":  [("P279", True), ("P361", True)],       # protein family; part of a complex
    "goterm":   [("P279", True)],                       # Gene Ontology parent
    "disease":  [("P279", True)],
    "symptom":  [("P279", True)],
    "role":     [("P279", True)],                       # chemical role: statin -> lipid-lowering agent
    "taxon":    [("P171", True)],                       # parent taxon: species -> genus -> family
})

# id, topic, what A is, r1 (property, words), bridge type, r2 (property, words), answer type, anchor, question
CORPORATE = [
    ("corp1", "corporate", "company", ("P749", "parent organization"), "org", ("P452", "industry"), "industry", 1,
     "In which industry does the parent organization of {a} operate?"),
    ("corp2", "corporate", "company", ("P127", "owned by"), "org", ("P452", "industry"), "industry", 1,
     "In which industry does the owner of {a} operate?"),
    ("corp3", "corporate", "product", ("P176", "manufacturer"), "org", ("P452", "industry"), "industry", 2,
     "In which industry does the maker of {a} operate?"),
    ("corp4", "corporate", "person", ("P108", "employer"), "org", ("P452", "industry"), "industry", 2,
     "In which industry does an employer of {a} operate?"),
    ("corp5", "corporate", "company", ("P355", "subsidiary"), "org", ("P1056", "product"), "product", 2,
     "Which product does a subsidiary of {a} make?"),
]

SCHOLAR = [
    ("sch1", "scholarly", "scientist", ("P184", "doctoral advisor"), "person", ("P101", "field of work"), "field", 1,
     "In which field did the doctoral advisor of {a} work?"),
    ("sch2", "scholarly", "scientist", ("P185", "doctoral student"), "person", ("P101", "field of work"), "field", 1,
     "In which field did a doctoral student of {a} work?"),
    ("sch3", "scholarly", "scientist", ("P800", "notable work"), "work", ("P921", "main subject"), "field", 1,
     "What is the main subject of a notable work by {a}?"),
    ("sch4", "scholarly", "scientist", ("P1066", "student of"), "person", ("P101", "field of work"), "field", 1,
     "In which field did the teacher of {a} work?"),
]

CHEM = [
    ("chem1", "chemistry", "compound", ("P129", "interacts with"), "protein", ("P680", "molecular function"), "goterm", 1,
     "{a} interacts with a protein. Which molecular function does that protein have?"),
    ("chem2", "chemistry", "compound", ("P129", "interacts with"), "protein", ("P682", "biological process"), "goterm", 1,
     "{a} interacts with a protein. In which biological process does that protein take part?"),
    ("chem3", "chemistry", "compound", ("P2175", "condition treated"), "disease", ("P780", "symptom"), "symptom", 1,
     "{a} is used to treat a condition. Which of these is a symptom of that condition?"),
    ("chem4", "chemistry", "compound", ("P2175", "condition treated"), "disease", ("P2176", "drug used"), "compound", 1,
     "{a} is used to treat a condition. Which other drug is used for that condition?"),
]

# Second round. The first round's answers had families whose names occur on most pages ("technology", "physics",
# "pain", "binding"), so a family-level mention said nothing about the answer and failed the chance check. These
# chains keep each domain's first hop and end in types whose families are specific names: a place's region, an
# organization's parent ("University of California" for UC Berkeley), an award's series, a species' genus.
CORPORATE += [
    ("corp6", "corporate", "company", ("P749", "parent organization"), "org", ("P159", "headquarters"), "place", 1,
     "Where is the headquarters of the parent organization of {a}?"),
    ("corp7", "corporate", "company", ("P355", "subsidiary"), "org", ("P159", "headquarters"), "place", 2,
     "Where is the headquarters of a subsidiary of {a}?"),
    ("corp8", "corporate", "product", ("P176", "manufacturer"), "org", ("P749", "parent organization"), "org", 2,
     "Which company is the parent organization of the maker of {a}?"),
    ("corp9", "corporate", "company", ("P127", "owned by"), "org", ("P159", "headquarters"), "place", 1,
     "Where is the headquarters of the owner of {a}?"),
]
SCHOLAR += [
    ("sch5", "scholarly", "scientist", ("P184", "doctoral advisor"), "person", ("P108", "employer"), "org", 1,
     "Which institution employed the doctoral advisor of {a}?"),
    ("sch6", "scholarly", "scientist", ("P184", "doctoral advisor"), "person", ("P69", "educated at"), "college", 1,
     "Where did the doctoral advisor of {a} study?"),
    ("sch7", "scholarly", "scientist", ("P184", "doctoral advisor"), "person", ("P166", "award"), "award", 1,
     "Which award did the doctoral advisor of {a} receive?"),
    ("sch8", "scholarly", "scientist", ("P185", "doctoral student"), "person", ("P108", "employer"), "org", 1,
     "Which institution employed a doctoral student of {a}?"),
]
CHEM += [
    ("chem5", "chemistry", "compound", ("P703", "found in taxon"), "taxon", ("P183", "endemic to"), "place", 2,
     "{a} is found in a species. Where is that species endemic?"),
    ("chem6", "chemistry", "compound", ("P703", "found in taxon"), "taxon", ("P171", "parent taxon"), "taxon", 1,
     "{a} is found in a species. To which genus does that species belong?"),
    ("chem7", "chemistry", "compound", ("P176", "manufacturer"), "org", ("P159", "headquarters"), "place", 2,
     "Where is the headquarters of the company that makes {a}?"),
]

SETS = {"corporate": (CORPORATE, T), "scholar": (SCHOLAR, T), "chem": (CHEM, T)}
ALL_CHAINS = CORPORATE + SCHOLAR + CHEM
