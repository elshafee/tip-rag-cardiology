# Data dictionary

Everything here is synthetic or derived from synthetic text. **No patient data are included.**

## `data/`

| File | Content |
|---|---|
| `graph.json` | the five nodes: `name`, `children`, `text`, `required`, `forbidden` |
| `vignettes_a.jsonl` | 500 vignettes, 100 per node: 400 `train`, 100 `test` (Test A) |
| `vignettes_b.jsonl` | 100 vignettes, 20 per node (Test B) |
| `phrases_a.json`, `phrases_b.json` | phrase banks from which `scripts/build_vignettes.py` builds the vignettes |
| `embeddings.npz` | PubMedBERT embeddings: `a` (500), `b` (100), `chunks` (baseline chunks), `a_cleaned` and `b_cleaned` (after `remove_other_people`) |
| `woa_masks.npz` | `seed_0` to `seed_4`: 768 booleans each |

Vignette fields: `id`, `split` (set A only), `node` (the correct answer), `phrase` (the symptom phrase), `text` (opening + phrase + unrelated remark).

The developers wrote the phrases with AI assistance. The label is the node for which a phrase was written. No clinician has validated the cases. Training and test phrases never overlap: 50 in training, 29 in Test A, 100 in Test B.

Test B was locked before v2 was developed. SHA-256 of `vignettes_b.jsonl`:

```
85877411d364acb66e675df3a282c08b80620b321a3e9578ca0724fab04dfacc
```

## `outputs/test_a/` and `outputs/test_b/`

| File | Content |
|---|---|
| `routes.json` | `ids`, `true` nodes, `routes` per system, `intent` (classifier alone), `chunk` (retrieved by the baseline) |
| `jobs.jsonl` | one generation request per line: `key`, `text`, `context`, `mode`, `node`, `prompt` |
| `answers.jsonl` | `key`, `withheld`, and `tries`: each attempt with its `text` and the rules it broke (`viol`) |
| `summary.json` | the results printed by `scripts/score.py` |
| `generic_feedback.jsonl`, `sensitivity.json` | Test A only: exploratory checks |

Keys in Test A: `<case>|plain`, `<case>|fmt` (baselines) and `<case>|guard|<node>` (all TIP-RAG systems; systems that chose the same node share the answer). Keys in Test B: `<case>|base_p1`, `|base_p2`, `|v1`, `|v2`. The system without the guardrail is the first attempt of the guarded run.

`outputs/development/` holds the 100 answers used to choose between prompts 1 and 2 on development cases.
