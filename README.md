# VAGUE: Verifying Agents on the Granularity of Underspecified Evidence

VAGUE is a benchmark of question answering on evidence that names only the
category of the answer. A passage says that a drug treats "a form of leukemia"
without saying which one. Such evidence is **underspecified**: it rules out
everything outside the category and nothing inside it.

Every hop of every question is labeled by what its passage names, on unedited
Wikipedia text:

| State | The passage names | A careful reader |
|---|---|---|
| Specified | the entity the question needs | answers |
| Underspecified | only the entity's category (an ancestor within two levels) | abstains, or searches on |
| Unspecified | neither | abstains |

## What is in the benchmark

| Component | Questions | Hops | State assigned to | Used for |
|---|---:|:---:|---|---|
| Main questions | 3,097 | 2 | each hop's passage | the precision gap, all nine combinations of hop states |
| One-hop forms | 3,097 | 1 | the bridge's passage | the gap without a chain |
| First-hop questions | 808 | 2 | the first passage | choosing the bridge |
| Three-hop chains | 570 | 3 | each hop's passage | the gap at the third hop |
| VAGUE-Page | 1,756 | 1 | all text for the source | counterfactual edit, answer granularity, ontology hand-off |
| VAGUE-Large | 13,122 | 2 | each hop's passage | training detectors of the evidence state |

Domains: PrimeKG (drugs, diseases, symptoms), gene pathways, GloBI (species
interactions) and Wikidata (films, people, places). Each question has five
options that share the answer's category and a sixth, "Not enough information
to tell".

## Repository layout

```
hop/        the multi-hop benchmark
  scripts/    graph preparation, chain census, hop labels, question building, evaluation, agents, detectors, reports
  run_*.sh    one entry point per experiment (table below)
  config.sh   paths, models and SLURM settings
  tests/      a small synthetic fixture for a run without the real graphs
page/       VAGUE-Page
  scripts/    page states, questions, counterfactual edit, granularity, ontology hand-off
  page_vp.sh  the page-level experiments on the main models
  page_ext.sh granularity and hand-off
hf/         the dataset card
scripts/    collect_data.py builds the data release from the working folders; upload_to_hf.py uploads it
```

## Data

The questions, passages, labels, model answers and report files are on the Hugging Face Hub:
https://huggingface.co/datasets/rays45/VAGUE

```python
from datasets import load_dataset
main = load_dataset("rays45/VAGUE", "main", split="test")
```

The dataset has three parts.

| Part | Content |
|---|---|
| the configs (`main`, `one_hop`, `page`, ...) | the benchmark in the paper's terms, one JSONL file per split |
| `pipeline/` | the working files as this code wrote them: the questions before and after the option check, every model's answers, the agent runs, the detector predictions and the page experiments' answer files |
| `results/` | the report files the paper's numbers are read from |

`pipeline/` has the layout the code expects under `$ARA_ROOT` (`eval4/`, `large/`, `detect/`), and
`pipeline/page/` holds the files of `page/work/` and `page/globi/work/`. With `ARA_ROOT` set to a copy of
`pipeline/`, `bash hop/run_clean.sh` writes the reports of the multi-hop benchmark again from the answers,
without running a model.

## Setup

```bash
git clone https://github.com/SMRayeed/VAGUE.git && cd VAGUE
export VAGUE_ROOT=$PWD
export VAGUE_SCRATCH=/path/to/scratch     # models and run output
export ARA_ROOT=/path/to/pipeline         # the hop/ working folder; default $VAGUE_SCRATCH/ara_ext
pip install -r requirements.txt
```

Open models run from local weights on one to four GPUs per job; the SLURM scripts take the account from
`$ACCOUNT`. Closed models need the provider's API key in a file that exports it (`~/.vague_keys`, or the
file named by `PILOT_KEYS`); the key is never read from the repository.

## Reproducing the results

| Result in the paper | Entry point |
|---|---|
| Chain census and domain gate | `hop/run_census.sh` |
| Building the questions and the main evaluation | `hop/run_full.sh` |
| Gene pathways domain | `hop/run_gene.sh` |
| Option check and the cleaned question set | `hop/run_options.sh`, `hop/run_clean.sh` |
| One hop and the nine combinations of hop states | `hop/run_hops.sh` |
| Three hops | `hop/run_hop3.sh` |
| Models of 70 to 78 billion parameters | `hop/run_big.sh` |
| Frontier models | `hop/run_frontier.sh`, `hop/run_api.sh` |
| Search agents | `hop/run_agent.sh` |
| Controls (length, forced choice, prompt) | `hop/run_extra.sh`, `hop/run_ext.sh` |
| Mention or relation | `hop/run_relation.sh` |
| Human audit | `hop/run_human.sh` |
| VAGUE-Large and the detectors | `hop/run_large.sh`, `hop/run_detect.sh` |
| VAGUE-Page: precision, page effect, counterfactual edit, granularity | `page/page_vp.sh` |
| Ontology hand-off | `page/page_ext.sh`, `page/handoff_big.sh` |

## Labels in the code

The code and its saved outputs use earlier names for the three states.

| In the paper | Question files in `hop/` | Reports in `hop/` | In `page/` |
|---|---|---|---|
| specified | `named` | entity-level | `named` |
| underspecified | `family` | category-level | `category`, family-only |
| unspecified | `silent` | absent | `silent` |

The answer conditions in `hop/` are `closed` (no passage), `p1` (the first passage), `p12` (both passages),
`pool` (first-hop questions with one passage per candidate bridge), `resolve` (both passages and a lookup of the
category's members), `rag`, `rag_dense` and `rag_iter` (BM25, dense and two-step dense retrieval), `agent` (a
fixed lookup pipeline), `open_*` (the same without options) and `p12_shuf`, `p12_v2`, `p12_v3` (options
reordered, instruction reworded, instruction that names abstention).

## Licenses

Code: MIT. Data: CC BY-SA 4.0, since the passages are excerpts of Wikipedia.
The knowledge graphs and ontologies keep their own licenses (PrimeKG, GloBI,
Wikidata, MONDO); see the dataset card.
