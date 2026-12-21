# hop/: the multi-hop benchmark

This folder builds the multi-hop questions, labels the evidence at every hop,
and runs every evaluation on them.

## Settings

`config.sh` holds the paths, the model list and the SLURM settings; every value
can also be set in the environment. Inputs, caches and results are written
under `$ARA_ROOT`. The steps of each entry point are listed in the comment
block at its top.

## Entry points

| Script | What it does |
|---|---|
| `run_census.sh` | the chain census: `prepare` the graphs, count chains from the `graph`, label both hops on `text` |
| `run_ext.sh` | the census for further candidate domains |
| `run_full.sh` | builds the evaluation questions and runs the main conditions |
| `run_gene.sh` | the gene pathways domain: `census`, `build` |
| `run_options.sh`, `run_clean.sh` | the option check and the cleaned question set |
| `run_hops.sh` | the one-hop forms and the nine combinations of hop states |
| `run_hop3.sh` | three-hop chains: `prepare`, `submit` |
| `run_big.sh` | models of 70 to 78 billion parameters |
| `run_api.sh`, `run_frontier.sh` | frontier models |
| `run_agent.sh` | search agents with an abstain action |
| `run_extra.sh` | the length, forced-choice and prompt controls |
| `run_relation.sh` | the mention-or-relation check |
| `run_human.sh` | the human audit sheets and their scoring |
| `run_large.sh` | VAGUE-Large: a deeper `census`, the build, the splits |
| `run_detect.sh` | detectors of the evidence state: `data`, `train`, baselines, decline rules |
| `run_pilot.sh` | a small end-to-end run |

## Tests

`tests/` builds a small synthetic graph with fake pages, so the census and the
labeling can be run without the real graphs or network access.

## Labels in the code

Question files write the three states as `named`, `family` and `silent`; reports print them as entity-level,
category-level and absent (specified, underspecified and unspecified in the paper).
