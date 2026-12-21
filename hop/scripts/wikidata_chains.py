"""The Wikidata domain: entity types, what counts as each type's family, and the two-hop chains.

A chain is A -r1-> B -r2-> C, each relation a Wikidata property. The bridge B and the answer C each belong to a
type, and a type's family is whatever grouping Wikidata records for it: the region a town lies in, the parent
of a studio, the band a singer belongs to, the university a college is part of, the series a novel is in.
Add a chain by adding a row to CHAINS; add a bridge type by adding a row to TYPES.

`anchor` says which hop to start the sample from (the rarer property, so the query stays small).
"""

# type -> [(property, fetch siblings?)]. Siblings are not fetched under very broad parents such as a country.
TYPES = {
    # A country is not used as a place's family: country names occur on almost any page, so in the first census
    # "family only" for places matched unlinked targets more often than linked ones.
    "place":    [("P131", True)],                          # located in the administrative territory
    "org":      [("P749", True), ("P361", True), ("P127", True)],   # parent organization; part of; owned by
    "person":   [("P463", True), ("P53", True), ("P54", True)],     # member of; family; sports team
    "college":  [("P361", True), ("P749", True)],          # part of; parent organization
    "work":     [("P179", True), ("P8345", True)],         # part of the series; media franchise
    # Only "part of" for awards: class parents such as "film award" matched 80% of unlinked targets.
    "award":    [("P361", True)],                          # part of (Academy Award for Best Director -> Academy Awards)
    "team":     [("P118", True), ("P749", True), ("P361", True)],   # league; parent club
    "label":    [("P749", True), ("P127", True)],          # parent label; owned by
    "language": [("P279", True), ("P361", True)],          # language family
    "position": [("P279", True), ("P361", True)],          # broader office
    "genre":    [("P279", True)],
    "ship":     [("P289", True)],                          # vessel class
}

# id, topic, what A is, r1 (property, words), bridge type, r2 (property, words), answer type, anchor, question
CHAINS = [
    ("geo1", "geography", "person", ("P19", "birthplace"), "place", ("P190", "twin town"), "place", 2,
     "Which town is twinned with the birthplace of {a}?"),
    ("geo2", "geography", "organization", ("P159", "headquarters"), "place", ("P190", "twin town"), "place", 2,
     "Which town is twinned with the place where {a} has its headquarters?"),
    ("film1", "film", "film", ("P272", "production company"), "org", ("P159", "headquarters"), "place", 1,
     "Where is the headquarters of the company that produced {a}?"),
    ("film2", "film", "film", ("P57", "director"), "person", ("P19", "birthplace"), "place", 1,
     "Where was the director of {a} born?"),
    ("film3", "film", "film", ("P144", "based on"), "work", ("P50", "author"), "person", 1,
     "Who wrote the work that {a} is based on?"),
    ("film4", "film", "film", ("P57", "director"), "person", ("P166", "award"), "award", 1,
     "Which award did the director of {a} receive?"),
    ("tv1", "film", "television series", ("P449", "broadcaster"), "org", ("P159", "headquarters"), "place", 1,
     "Where is the headquarters of the network that first broadcast {a}?"),
    ("music1", "music", "album or song", ("P264", "record label"), "label", ("P159", "headquarters"), "place", 1,
     "Where is the headquarters of the record label that released {a}?"),
    ("music2", "music", "album or song", ("P175", "performer"), "person", ("P19", "birthplace"), "place", 1,
     "Where was the performer of {a} born?"),
    ("music3", "music", "album or song", ("P175", "performer"), "person", ("P264", "record label"), "label", 1,
     "Which record label is the performer of {a} signed to?"),
    ("edu1", "education", "person", ("P69", "educated at"), "college", ("P131", "location"), "place", 1,
     "Where is the school or college that {a} attended?"),
    ("edu2", "education", "person", ("P184", "doctoral advisor"), "person", ("P108", "employer"), "org", 1,
     "Which institution employed the doctoral advisor of {a}?"),
    ("sport1", "sports", "athlete", ("P54", "team"), "team", ("P115", "home venue"), "place", 2,
     "What is the home venue of a team that {a} played for?"),
    ("sport2", "sports", "athlete", ("P54", "team"), "team", ("P286", "head coach"), "person", 2,
     "Who is the head coach of a team that {a} played for?"),
    ("award1", "awards", "person", ("P166", "award"), "award", ("P1027", "conferred by"), "org", 2,
     "Which body confers an award that {a} received?"),
    ("pol1", "politics", "person", ("P39", "position held"), "position", ("P1001", "jurisdiction"), "place", 2,
     "Over which place does an office held by {a} have jurisdiction?"),
    ("people1", "people", "person", ("P26", "spouse"), "person", ("P69", "educated at"), "college", 1,
     "Where did the spouse of {a} study?"),
    ("people2", "people", "person", ("P22", "father"), "person", ("P166", "award"), "award", 1,
     "Which award did the father of {a} receive?"),
    ("people3", "people", "person", ("P26", "spouse"), "person", ("P19", "birthplace"), "place", 1,
     "Where was the spouse of {a} born?"),
    ("biz1", "business", "person", ("P108", "employer"), "org", ("P159", "headquarters"), "place", 1,
     "Where is the headquarters of an employer of {a}?"),
    ("biz2", "business", "product", ("P176", "manufacturer"), "org", ("P159", "headquarters"), "place", 1,
     "Where is the headquarters of the maker of {a}?"),
    ("game1", "games", "video game", ("P178", "developer"), "org", ("P159", "headquarters"), "place", 1,
     "Where is the headquarters of the studio that developed {a}?"),
    ("book1", "literature", "book", ("P123", "publisher"), "org", ("P159", "headquarters"), "place", 1,
     "Where is the headquarters of the publisher of {a}?"),
    ("book2", "literature", "book", ("P50", "author"), "person", ("P1412", "language"), "language", 1,
     "In which language did the author of {a} write?"),
    ("book3", "literature", "book", ("P50", "author"), "person", ("P166", "award"), "award", 1,
     "Which award did the author of {a} receive?"),
    ("art1", "art", "artwork", ("P195", "collection"), "org", ("P131", "location"), "place", 1,
     "Where is the collection that holds {a}?"),
    ("art2", "art", "building", ("P84", "architect"), "person", ("P19", "birthplace"), "place", 1,
     "Where was the architect of {a} born?"),
]
