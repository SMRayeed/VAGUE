"""A stand-in for the Wikidata query service: runs the same SPARQL text on a local triple file with rdflib.
Used when ARA_FAKE_SPARQL points at an N-Triples file (tests only; needs `pip install rdflib`)."""
import rdflib

PREFIX = ("PREFIX wd: <http://www.wikidata.org/entity/>\nPREFIX wdt: <http://www.wikidata.org/prop/direct/>\n"
          "PREFIX schema: <http://schema.org/>\nPREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n")


class FakeSparql:
    def __init__(self, path):
        self.g = rdflib.Graph()
        self.g.parse(path, format="nt")
        self.n = 0

    def run(self, query):
        self.n += 1
        res = self.g.query(PREFIX + query)
        return [{str(v): str(row[v]) for v in res.vars if row[v] is not None} for row in res]
