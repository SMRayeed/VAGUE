---
license: cc-by-sa-4.0
language:
- en
task_categories:
- question-answering
- multiple-choice
- text-classification
tags:
- multi-hop
- retrieval-augmented-generation
- abstention
- evidence-sufficiency
- knowledge-graph
- biomedical
pretty_name: VAGUE
size_categories:
- 10K<n<100K
configs:
- config_name: main
  default: true
  data_files:
  - {split: test, path: main/test.jsonl}
- config_name: one_hop
  data_files:
  - {split: test, path: one_hop/test.jsonl}
- config_name: first_hop
  data_files:
  - {split: test, path: first_hop/test.jsonl}
- config_name: three_hop
  data_files:
  - {split: test, path: three_hop/test.jsonl}
- config_name: final_hops
  data_files:
  - {split: test, path: final_hops/test.jsonl}
- config_name: final_hops_one_hop
  data_files:
  - {split: test, path: final_hops_one_hop/test.jsonl}
- config_name: large
  data_files:
  - {split: train, path: large/train.jsonl}
  - {split: validation, path: large/validation.jsonl}
  - {split: test, path: large/test.jsonl}
- config_name: large_first_hop
  data_files:
  - {split: train, path: large_first_hop/train.jsonl}
  - {split: validation, path: large_first_hop/validation.jsonl}
  - {split: test, path: large_first_hop/test.jsonl}
- config_name: detector
  data_files:
  - {split: train, path: detector/train.jsonl}
  - {split: validation, path: detector/validation.jsonl}
  - {split: test, path: detector/test.jsonl}
  - {split: eval, path: detector/eval.jsonl}
- config_name: page
  data_files:
  - {split: test, path: page/test.jsonl}
- config_name: page_edit_category
  data_files:
  - {split: test, path: page_edit_category/test.jsonl}
- config_name: page_edit_removed
  data_files:
  - {split: test, path: page_edit_removed/test.jsonl}
- config_name: length_padded
  data_files:
  - {split: test, path: length_padded/test.jsonl}
- config_name: length_trimmed
  data_files:
  - {split: test, path: length_trimmed/test.jsonl}
---

# VAGUE: Verifying Agents on the Granularity of Underspecified Evidence

VAGUE is a benchmark of question answering on evidence that names only the
category of the answer. Every hop of every question is labeled **specified**
(the passage names the entity), **underspecified** (it names only the entity's
category, an ancestor within two levels of the ontology) or **unspecified**
(neither), on unedited excerpts of English Wikipedia.

```python
from datasets import load_dataset
main = load_dataset("rays45/VAGUE", "main", split="test")
```

## Components

| Config | Split | Questions | Hops | Content |
|---|---|---:|:---:|---|
| `main` | test | 3,097 | 2 | the evaluation questions, in all nine combinations of the two hop states |
| `one_hop` | test | 3,097 | 1 | the main questions in their one-hop form |
| `first_hop` | test | 808 | 2 | questions that grade the choice of the bridge among four candidates |
| `three_hop` | test | 570 | 3 | chains joined from two questions that share a hop |
| `final_hops` | test | 401 | 2 | the final hops of the three-hop chains, asked in two hops |
| `final_hops_one_hop` | test | 401 | 1 | the same final hops, asked in one hop |
| `large` | train, validation, test | 10,937 | 2 | VAGUE-Large, two-hop questions |
| `large_first_hop` | train, validation, test | 2,185 | 2 | VAGUE-Large, first-hop questions |
| `detector` | train, validation, test, eval | 13,122 and 3,905 | 1 | one example per graded hop, for detectors of the evidence state |
| `page` | test | 1,756 | 1 | VAGUE-Page: single-hop questions on the passage a retriever returns from the source's page (856 PrimeKG, 900 GloBI) |
| `page_edit_category` | test | 412 | 1 | specified VAGUE-Page questions with every mention of the answer replaced by its category |
| `page_edit_removed` | test | 573 | 1 | specified VAGUE-Page questions with the sentences that mention the answer removed |
| `length_padded` | test | 890 | 2 | length control: unspecified second passages lengthened |
| `length_trimmed` | test | 621 | 2 | length control: underspecified second passages shortened |

The 3,905 evaluation questions are `main` and `first_hop`. Domains: PrimeKG
(`primekg`, 935 main questions), Wikidata (`wikidata`, 884), GloBI (`globi`,
644) and gene pathways (`genepath`, 634).

## Format

A two-hop question starts from entity `a`, passes through the bridge `b` and
asks for `c`. The question never names the bridge. Each question has five
content options that share the answer's category and one further option, "Not
enough information to tell". First-hop questions have four content options.
The main measure is precision among the questions a model answers.

| Field | Meaning |
|---|---|
| `id` | question identifier |
| `domain` | `primekg`, `genepath`, `globi` or `wikidata` |
| `pair` | the relation of the first hop and of the second hop |
| `a`, `b`, `c` | the start entity, the bridge and the answer |
| `question` | the question text |
| `options` | the options in order; letters A, B, C and so on |
| `answer` | the letter of the correct option |
| `decline_option` | the letter of "Not enough information to tell" |
| `passage_1`, `passage_2` | the Wikipedia excerpt for the first and for the second hop |
| `state_1`, `state_2` | `specified`, `underspecified` or `unspecified`, for each hop |
| `category_1`, `category_2` | the category an underspecified passage names; empty otherwise |
| `outcome` | `answerable` when both hops are specified; `unanswerable` when a hop is unspecified; `resolvable` otherwise |
| `valid_answers` | every entity that is a true answer to the question |
| `open_correct`, `open_category`, `open_wrong` | names used to score open-ended answers as correct, as the category, or as another option |
| `flags` | marks of the three kinds of flawed question listed in the paper's limitations; empty for the others |

Fields of single configs:

| Config | Field | Meaning |
|---|---|---|
| `one_hop`, `final_hops_one_hop` | `two_hop_question`, `a_two_hop`, `passage_1_two_hop` | the question, start entity and first passage of the two-hop form |
| `first_hop` | `bridges`, `pool` | the four candidate bridges and one passage for each |
| `three_hop` | `c2`, `state_3` | the second bridge, and the state of the final hop |
| `three_hop` | `x_id`, `y_id` | the two questions the chain is joined from |
| `three_hop` | `pool` | the passages of the later hops |
| `large`, `large_first_hop`, `detector` | `shares_eval_bridge` | whether the question shares a bridge with the evaluation questions |
| `detector` | `item`, `hop` | the question the example comes from, and which of its hops it grades |
| `detector` | `hop_question`, `candidates`, `passage` | the question for that hop, its options and its passage |
| `detector` | `label` | the state of that hop |

Fields of the three `page` configs:

| Field | Meaning |
|---|---|
| `id` | relation, page group, source and target, joined by a bar; the groups are written `named`, `category` and `silent` there |
| `domain`, `relation` | `primekg` or `globi`, and the relation the question asks about |
| `source`, `target` | the entity the question names, and the answer |
| `question`, `options`, `answer`, `decline_option` | as above |
| `passage` | the opening of the source's article and the text around every mention of the answer, its other names and its ancestors |
| `state` | `specified`, `underspecified` or `unspecified` |
| `tier` | 0 to 2 when the passage names the answer, 3 when it names only the category, 4 when it names neither |
| `target_names`, `category_names` | the names of the answer and of its category that are matched in the passage |
| `n_sibling` | how many of the four wrong options are siblings of the answer in the ontology |
| `category_used` | in `page_edit_category`, the category written in place of the answer |

## Model answers, working files and reports

| Folder | Content |
|---|---|
| `pipeline/eval4/` | the working files of the multi-hop benchmark as the code wrote them: the 4,092 questions before the option check (`items_*.jsonl`), the 3,905 after it (`option_check/items_clean/`), the questions removed and marked (`option_check/flags.csv`, `flagged/flags.csv`), and the one-hop, three-hop and length-control questions |
| `pipeline/eval4/answers/`, `answers_big/` | every answer of the nine open LLMs and of the three 70B to 78B LLMs, one file per model |
| `pipeline/eval4/api_batch/answers/`, `api_onehop/answers/` | the frontier models' answers, one file per model and reasoning effort |
| `pipeline/eval4/agent/` | the search agents' runs: every search, page opened, observation and final answer |
| `pipeline/eval4/answers_onehop/`, `answers_final_hops*/`, `answers_threehop_large/` | answers on the one-hop forms and on the three-hop chains |
| `pipeline/eval4/answers_pad/`, `answers_trim/`, `answers_reason/`, `answers_scores/` | the length controls, the reasoning models, and answers saved with letter probabilities |
| `pipeline/eval4/judged_answers/` and the other `judged` folders | the judge model's reading of the open-ended answers |
| `pipeline/large/`, `pipeline/detect/` | VAGUE-Large, the detector examples and every detector's predictions |
| `pipeline/page/questions/` | the VAGUE-Page questions as the page code builds them |
| `pipeline/page/work/`, `pipeline/page/globi/work/` | VAGUE-Page answers of the twelve open LLMs (unedited pages, the two edits, open-ended answers), the page state of every measured fact (`me_bal_union.csv`, `globi_tiers.csv`), and the hand-off files |
| `results/hop/`, `results/page/` | the report files the paper's numbers are read from |
| `audit/` | the sheets of the two annotators (120 questions, 112 of them in the benchmark) and the key that maps each row to a question; the annotators' notes are left as written and use `NAMED`, `FAMILY` and `SILENT` for the three states |
| `MANIFEST.json` | record count, size and SHA-256 of every file |

An answer record has `id`, `cond`, `model`, `pick` (the letter chosen) and `reply`. The conditions are
`closed` (no passage), `p1` (the first passage), `p12` (both passages), `pool` (first-hop questions with one
passage per candidate bridge), `resolve` (both passages and a lookup of the category's members), `rag`,
`rag_dense` and `rag_iter` (BM25, dense and two-step dense retrieval), `agent` (a fixed lookup pipeline),
`open_*` (the same without options) and `p12_shuf`, `p12_v2`, `p12_v3` (options reordered, instruction
reworded, instruction that names abstention). Answer files cover all 4,092 questions; the reports score the
3,905 that passed the option check.

The files under `pipeline/` and `results/` write the three states with earlier names: `named`, `family` and
`silent` in question files (`category` for the middle state in the page files), and entity-level,
category-level and absent in reports.

## How it was built

Chains come from the knowledge graphs. Each hop's state is assigned by matching
the target's title, redirects and exact ontology synonyms, and its ancestors,
against the source entity's Wikipedia article. A relation keeps its
underspecified label only when the true rate is at least three times the rate
on unrelated targets. Distractors are siblings of the answer and never an
ancestor, a descendant or another true answer. A final option check removed 187
of 4,092 questions. Two annotators audited 112 questions; they agree with each
other at kappa 0.91 on the first hop and 0.74 on the second, and with the
labels at 0.60 to 0.71.

VAGUE-Large uses the same labels and rules with looser caps and has not been
through the option check. It reuses no chain of the evaluation questions, its
splits are made by bridge, and 7,265 of its 13,122 questions share no bridge
with the evaluation questions.

## Intended use

Evaluating whether LLMs and search agents answer, abstain or search on when
evidence is underspecified, and training detectors of the evidence state. The
evaluation configs are for testing only.

## Sources and licenses

Passages are excerpts of English Wikipedia (CC BY-SA 4.0), so the dataset is
released under CC BY-SA 4.0. Facts and hierarchies come from PrimeKG, GloBI,
Wikidata and MONDO, each under its own license.

## Citation

```
@misc{vague2027,
  title = {VAGUE: Verifying Agents on the Granularity of Underspecified Evidence},
  year = {2027}
}
```
