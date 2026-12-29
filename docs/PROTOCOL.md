# Evaluation protocol

> Published copy of the working protocol. Notes about an earlier implementation were removed, and file names
> follow this repository. The design, the amendments, their order and their dates are unchanged.

Written 2026-12-25, before any code was run or any test case was scored.
Later changes go under "Amendments", with the reason and whether test results had been seen.

## Data
- 500 synthetic vignettes, 100 per graph node, 400 train / 100 test (20 test per node).
- Train and test use separate phrase banks, so no symptom phrase occurs in both.
- The label comes from the node a vignette was written for.
- Limitation: vignettes are template-based and newly written with AI assistance. No clinician has
  validated them.

## Systems (same LLM file, temperature, context, token limit and seed)
- Baseline: ChromaDB, PubMedBERT embeddings, 1000/200 character chunks, top-1 retrieval.
- TIP-RAG: NB-WOA (50 agents, 30 iterations), rules, XGBoost fusion below 0.85 confidence,
  guardrail with at most 3 attempts; unresolved responses are withheld.
- Extra control: baseline retrieval with the SAME output-format instruction as TIP-RAG.
  Without it, adherence mostly measures whether the format was requested.
- Ablations: without NB-WOA (all 768 dimensions), without rules, without guardrail.

## WOA fitness
Cross-validated accuracy inside the 400 training cases. The test set is never used in the search.

## Outcomes, on the same 100 test cases for every system
1. Protocol adherence against the TRUE node. A response that satisfies the wrong node's
   requirements is a failure. Withheld responses are failures.
2. Adherence against the ROUTED node, reported separately.
3. Entity-level F1 against the true node's reference text.
4. Claim support (FActScore-style) against the true node's reference text. The automatic
   checker is described in full and not called FActScore unless it follows the original method.
5. Routing and intent accuracy on train (cross-validated) and on test.
6. Withheld rate, attempts per case, latency.

## Statistics
Paired bootstrap with 10,000 resamples for F1 and claim support; McNemar's exact test for
adherence; 95% intervals throughout.

## Rules
- Development uses training cases only.
- The test set is scored once, after code and settings are frozen (hashes recorded).
- All outcomes are reported, including any where the baseline is better.

## Amendments
All made on 2026-12-25 BEFORE any test case was embedded, routed, generated or scored.
1. Cross-validation is grouped by symptom phrase, so a phrase is never in both folds.
2. WOA seed 0 is used for the test because it is the first seed, not because it is the best.
   Seeds 1-4 are reported for routing only.
3. "Without guardrail" is the first draft of the guarded run (same prompt and seed).
4. Terms are matched ignoring case and hyphens. Matching ignores negation.
5. Guideline text follows the 2023 ESC guideline that the paper cites.
6. Entity F1 uses SciSpaCy en_ner_bc5cdr_md (chemicals and diseases), averaged over cases.
   Withheld or empty responses score 0.
7. Claim support: each sentence or list item with at least 4 content words is a claim. It is
   supported if at least 60% of its content words, and all its numbers, occur in the true node's
   text or the patient statement. This is a lexical proxy, NOT FActScore. Primary analysis uses
   cases that both systems answered; a second analysis scores withheld responses as 0.
8. Primary comparisons: TIP-RAG vs plain baseline, and TIP-RAG vs format-matched baseline.
9. Latency is measured with three parallel workers, so it is not a deployment benchmark.
10. Known rule weakness left as is: phrases such as "heart attack" or "STEMI" in family history
    or worry trigger the STEMI rule. It was seen on training cases and not tuned away.

## Exploratory tests, added 2026-12-25 AFTER the main test results were seen
These do not replace the main result. No rule, prompt, mask or vignette was changed.
E1. End-to-end runs with WOA seeds 1-4.
E2. Guardrail retries with a generic message that does not name the missing terms.
E3. Bootstrap that resamples test symptom phrases (clusters) instead of single cases.
E4. MIMIC-IV: 600 admissions, 200 each with principal diagnosis NSTEMI (high-risk node), unstable
    angina (suspected NSTE-ACS node) and non-specific chest pain (low-risk node), one per patient,
    random seed 20261225. Text is a template from age, sex, first-24 h troponin flags, diabetes and
    dialysis codes. The diagnosis is never in the text. STEMI and triage are left out because no ECG
    or triage note is available. Labels are billing diagnoses, not clinician-assigned pathways.
E4 change before sampling: only 149 unstable-angina patients exist, so groups are 226 NSTEMI, 149 unstable angina, 225 chest pain.

## Version 2 (improvement), added 2026-12-25 after seeing the main test results
- New locked test: data/vignettes_b.jsonl, 100 cases, 100 different phrases, SHA-256 in docs/DATA.md,
  written BEFORE any improvement was tried. Limitation: same author as the system.
- Development data: the original 500 cases only (their test part is now development data).
- Choices are made by phrase-grouped cross-validation. Version 1 and version 2 and both baselines
  are scored on Test B once. The version 1 result on the first test stays in the report.
- Router v2 (frozen): sentences about other people are removed, logistic regression (scaled, C=0.01)
  on all 768 PubMedBERT dimensions, rules v2 first. WOA, Naive Bayes and XGBoost are dropped: on
  development data logistic regression was better. Rules v2 were written while looking at development
  phrases, so their development accuracy (91.3%) is optimistic.
- Prompt v2: asks for every recommendation in the context with drug names, doses, times and numbers
  kept exactly. It does not list the scored terms. Prompt choice is automatic on 50 development
  cases (true-node context): use v2 if mean F1 is higher and first-draft adherence is not lower.
- The baseline is scored with prompt v1 and with prompt v2. LLM, temperature and retries unchanged.

## E5. Version 2 on the same 600 MIMIC-IV admissions, added 2026-12-26 BEFORE it was run
- Version 2 is used exactly as frozen on 2026-12-25 (router, rules v2, prompt v2, LLM, retries). Nothing is tuned for MIMIC-IV.
- Compared with: version 1 (existing outputs), the format-matched baseline (existing outputs) and the baseline with prompt v2 (new).
- Primary: adherence to the true node, version 2 vs baseline with prompt v2. Also: version 2 vs version 1, version 2 without guardrail,
  entity F1, routing accuracy, wrong-node answers, withheld answers, and adherence per diagnosis. McNemar exact test, 95% exact intervals.
- Scored once and reported whatever the result. Known before running: version 1 results on these cases and the text template, both of which
  were seen before this step, so E5 is exploratory. Identical prompts are generated once. Same limits as E4 (template text, billing labels).
