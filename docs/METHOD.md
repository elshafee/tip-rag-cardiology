# Method and where to find it in the code

## 1. Guideline graph (`data/graph.json`)

Five nodes. Each has a short text, a list of required terms and a list of forbidden terms.

| Node | Meaning | Required | Forbidden |
|---|---|---|---|
| `triage_initial` | first contact, no result yet | ECG, troponin, vital signs | fibrinolysis, discharge |
| `stemi_suspected` | suspected STEMI | antiplatelet, heparin, PCI | discharge, rule-out |
| `nstemi_suspected` | suspected NSTE-ACS, work-up continues | troponin, ECG, GRACE | fibrinolysis, discharge |
| `nstemi_high_risk` | high-risk NSTE-ACS | antiplatelet, heparin, angiography | fibrinolysis, discharge |
| `nstemi_low_risk` | low risk, infarction ruled out | rule-out, discharge, GRACE | fibrinolysis, heparin |

## 2. Embeddings (`tiprag/embedding.py`)

Mean-pooled PubMedBERT (BiomedBERT, abstracts and full text), 768 dimensions. The model and tokenizer revisions are fixed.

## 3. Router v1 (`RouterV1` in `tiprag/routing.py`)

1. `rule_v1` returns a node only if exactly one of its three branches holds.
2. Otherwise Naive Bayes decides, if its highest probability is at least 0.85.
3. Otherwise the geometric mean of the Naive Bayes and XGBoost probabilities decides.

The classifiers use 150 of the 768 dimensions, chosen by a binary Whale Optimization Algorithm (`tiprag/woa.py`): 50 agents, 30 iterations, seed 0. The fitness is the accuracy in five-fold cross-validation on the 400 training cases, with each symptom phrase kept in one fold.

## 4. Router v2 (`RouterV2`)

1. `remove_other_people` drops sentences about relatives, friends or things read online.
2. `rule_v2` checks the branches in order of urgency.
3. Otherwise scaled logistic regression (C = 0.01) on all 768 dimensions decides.

It was developed on the 500 vignettes of set A only. Test B had been written and locked before.

**Known weakness:** a normal troponin sends a case to the low-risk node. Unstable angina has a normal troponin by definition, so these patients are routed wrongly unless the text mentions another warning sign.

## 5. Generation and guardrail (`tiprag/generation.py`, `tiprag/guardrail.py`)

- llama.cpp, context 3,072 tokens, temperature 0.1, at most 400 new tokens, seed 1000 + attempt number.
- An answer passes if it has the three sections, every required term, no forbidden term and no refusal.
- A failed answer is returned to the model with the list of problems. After three failed attempts it is withheld.

The guardrail matches words. It ignores negation ("do not give fibrinolysis" counts as containing the forbidden term), it does not check doses, and it cannot detect a wrong route.

## 6. Baseline (`tiprag/retrieval.py`)

ChromaDB with cosine similarity over the same five node texts, joined and split into chunks of 1,000 characters with an overlap of 200. The best chunk is given to the same language model. Prompts: plain, with the TIP-RAG output format, or with prompt 2.

## 7. Measures (`tiprag/metrics.py`)

| Measure | Definition |
|---|---|
| Adherence, correct node | the answer passes the guardrail rules of the **true** node |
| Adherence, selected node | the answer passes the rules of the node the router chose |
| Entity F1 | overlap of drugs and diseases (SciSpaCy `en_ner_bc5cdr_md`) between the answer and the true node text |
| Claim support | share of sentences with at least 60% of their content words, and all their numbers, in the true node text or the patient statement. A word-overlap measure, **not** FActScore |

Withheld answers score 0. Intervals are exact (Clopper–Pearson) for adherence and from 10,000 paired bootstrap samples for differences. Adherence is compared with McNemar's exact test.
