"""The three graphs: which relations are used, the entity type on each end, and the relation pairs that make
two-hop chains A -r1-> B -r2-> C. Edit `pairs` to add or drop a chain type; nothing else needs to change.

Each hop's target needs a hierarchy (parents_<type>.csv), because "family only" is defined by it:
    hop 1 target = the bridge B, hop 2 target = the answer C.
"""

GRAPHS = {
    # PrimeKG: drug -> disease -> phenotype. Diseases sit in MONDO, phenotypes in HPO.
    "primekg": {
        "relations": {
            "indication": ("drug", "disease"),
            "contraindication": ("drug", "disease"),
            "phenotype present": ("disease", "phenotype"),
            "treated with": ("disease", "drug"),      # indication read from the disease; drug classes from ChEBI
        },
        "pairs": [("indication", "phenotype present"), ("contraindication", "phenotype present"),
                  ("treated with", "contraindication")],
        "depth": 2,
    },
    # Hetionet: compound -> disease -> symptom or anatomy. Diseases sit in the Disease Ontology, symptoms in the
    # MeSH tree, anatomy in Uberon. Hetionet's presents and localizes edges come from literature co-occurrence.
    "hetionet": {
        "relations": {
            "treats": ("compound", "disease"),
            "palliates": ("compound", "disease"),
            "presents": ("disease", "symptom"),
            "localizes": ("disease", "anatomy"),
        },
        "pairs": [("treats", "presents"), ("treats", "localizes"), ("palliates", "presents"), ("palliates", "localizes")],
        "depth": 2,
    },
    # GloBI: species -> species -> species. The taxonomy (species -> genus -> family) is the hierarchy.
    "globi": {
        "relations": {
            "eats": ("taxon", "taxon"),
            "preysOn": ("taxon", "taxon"),
            "parasiteOf": ("taxon", "taxon"),
            "pollinates": ("taxon", "taxon"),
            "feedsOn": ("taxon", "taxon"),
        },
        # eats and preysOn overlap in GloBI, so the census also counts them as one relation
        "merge": {"feedsOn": ["eats", "preysOn"]},
        "pairs": [("feedsOn", "feedsOn"), ("eats", "eats"), ("preysOn", "eats"), ("preysOn", "preysOn"),
                  ("parasiteOf", "feedsOn")],
        "depth": 2,
        "binomials": True,
    },
    # Wikidata: relations and pairs come from work/wikidata/spec.json, written by prep_wikidata.py.
    "wikidata": {"relations": {}, "pairs": [], "depth": 2},
    # Extension domains (run_ext.sh). Each prep script writes spec.json into its work folder, as Wikidata does.
    "cyber": {"relations": {}, "pairs": [], "depth": 2},
    "genepath": {"relations": {}, "pairs": [], "depth": 2},
    "corporate": {"relations": {}, "pairs": [], "depth": 2},
    "scholar": {"relations": {}, "pairs": [], "depth": 2},
    "chem": {"relations": {}, "pairs": [], "depth": 2},
    # Synthetic graph for tests/smoke.sh.
    "fixture": {
        "relations": {"treats": ("drug", "disease"), "presents": ("disease", "sign")},
        "pairs": [("treats", "presents")],
        "depth": 2,
    },
}

# Two-hop question templates, for the item builder that follows the census. {a} is the source; B is never named.
QUESTIONS = {
    ("indication", "phenotype present"): "{a} is used to treat a disease. Which of these is a recorded feature of that disease?",
    ("contraindication", "phenotype present"): "{a} must not be given in a certain condition. Which of these is a recorded feature of that condition?",
    ("treated with", "contraindication"): "A certain drug is used to treat {a}. In which of these conditions must that drug not be given?",
    ("treats", "presents"): "{a} is used to treat a disease. Which symptom does that disease present with?",
    ("palliates", "presents"): "{a} relieves the symptoms of a disease. Which symptom does that disease present with?",
    ("treats", "localizes"): "{a} is used to treat a disease. Which body part does that disease affect?",
    ("palliates", "localizes"): "{a} relieves the symptoms of a disease. Which body part does that disease affect?",
    ("parasiteOf", "eats"): "Which species does the host of {a} feed on?",
    ("preysOn", "eats"): "Which species does the prey of {a} feed on?",
    ("eats", "eats"): "Which species does the food species of {a} feed on?",
    ("feedsOn", "feedsOn"): "Which species does the food species of {a} feed on?",
    ("parasiteOf", "feedsOn"): "Which species does the host of {a} feed on?",
    ("preysOn", "preysOn"): "Which species does the prey of {a} prey on?",
    ("uses software", "uses technique"): "{a} uses a piece of software. Which of these techniques does that software use?",
    ("targets", "in pathway"): "{a} acts on a protein. Which of these pathways is that protein part of?",
    ("targets", "in process"): "{a} acts on a protein. Which of these biological processes does that protein take part in?",
}
