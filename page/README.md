# page/: VAGUE-Page

Single-hop questions whose state belongs to all the text retrieved for the
source entity: drugs and diseases from PrimeKG (Wikipedia and PubMed abstracts,
MONDO as the hierarchy) and species interactions from GloBI (Wikipedia, the
taxonomy as the hierarchy).

## Entry points

| Script | What it does |
|---|---|
| `run_all.sh`, `pipeline.sh` | prepares the PrimeKG data, assigns the page states, builds the questions |
| `globi.sh` | the same for GloBI |
| `page_vp.sh` | the page experiments on the main models: `check`, `test`, `submit`, `status`, `report` (precision, page effect, counterfactual edit, open-ended granularity) |
| `page_ext.sh` | granularity and the ontology hand-off: `setup`, `submit`, `status`, `counts`, `report` |
| `handoff_big.sh` | the hand-off with a larger model |
| `extras.sh` | further checks on the abstention questions |

`config.sh`, `config_globi.sh` and `config_extend.sh` hold the settings. The
granularity report needs the MONDO file: set `EXT_OBO=/path/to/mondo.obo` on the
same line as the command.

## Labels in the code

The code and its outputs call the three states `named`, `family` or
`family-only`, and `silent` (specified, underspecified and unspecified in the
paper).
