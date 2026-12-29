# Results

All values are percentages unless stated. Each test was scored once, after the system was frozen. The Test A and Test B tables come from `outputs/*/summary.json`.

## Test A: 100 held-out synthetic vignettes

| System | Adherence, correct node (95% CI) | Adherence, selected node | Entity F1 | Claim support | Withheld |
|---|---|---|---|---|---|
| Baseline, plain | 0 (0–3.6) | – | 16.9 | 7.4 | 0 |
| Baseline, same format | 12 (6.4–20.0) | – | 26.9 | 14.4 | 0 |
| **TIP-RAG v1** | **55 (44.7–65.0)** | 95 | 42.7 | 28.4 | 5 |
| Without guardrail | 41 (31.3–51.3) | 68 | 44.6 | 27.5 | 0 |
| Without WOA | 59 (48.7–68.7) | 94 | 43.3 | 29.8 | 6 |
| Without rules | 54 (43.7–64.0) | 94 | 39.9 | 31.1 | 6 |

- TIP-RAG v1 against the baseline with the same format: 47 cases won, 4 lost, p < 0.001.
- Guardrail: 14 won, 0 lost, p < 0.001.
- WOA: 1 won, 5 lost, p = 0.22. Rules: 13 won, 12 lost, p = 1.0. **Neither showed a benefit.**
- The route was correct in 57 of 100 cases. When it was correct, 53 of 57 answers adhered. 42 answers were delivered for the wrong node.
- Held-out accuracy of the intent classifier (Naive Bayes on the WOA features): 57%. Its accuracy on its own training data is 85%, which shows why training accuracy should not be reported alone.

Exploratory checks, added after these results were seen: five WOA seeds gave an adherence of 55 to 61; feedback that did not name the missing terms gave 51 instead of 55 (p = 0.22); resampling the 29 symptom phrases instead of the cases gave an interval of 40.9–69.2 for TIP-RAG.

## Test B: 100 new synthetic vignettes

| System | Adherence, correct node (95% CI) | Entity F1 | Claim support | Answers for the wrong node |
|---|---|---|---|---|
| Baseline, prompt 1 | 19 (11.8–28.1) | 30.3 | 16.6 | – |
| Baseline, prompt 2 | 24 (16.0–33.6) | 32.6 | 27.6 | – |
| TIP-RAG v1 | 52 (41.8–62.1) | 41.7 | 24.3 | 45 |
| **TIP-RAG v2** | **91 (83.6–95.8)** | 73.9 | 66.6 | 8 |
| TIP-RAG v2 without guardrail | 77 (67.5–84.8) | 72.8 | 64.4 | 8 |

v2 against v1: 41 won, 2 lost, p < 0.001. v2 against the baseline with prompt 2: 67 won, 0 lost, p < 0.001.

## MIMIC-IV: 600 admissions (exploratory, aggregates only)

Principal diagnosis NSTEMI (226), unstable angina (149) or non-specific chest pain (225). The text is a template made from age, sex, troponin flags, diabetes and dialysis; the diagnosis is not in the text.

| System | Adherence, correct node (95% CI) | Entity F1 | Correct route | Withheld (n) | Answers for the wrong node (n) |
|---|---|---|---|---|---|
| Baseline, plain | 0 | 32.4 | – | 0 | – |
| Baseline, prompt 1 | 17.5 (14.5–20.8) | 32.1 | – | 0 | – |
| Baseline, prompt 2 | 36.2 (32.3–40.2) | 35.1 | – | 0 | – |
| TIP-RAG v1 | 60.8 (56.8–64.8) | 47.2 | 67.3 | 62 | 173 |
| **TIP-RAG v2** | **66.2 (62.2–69.9)** | 63.9 | 66.2 | <10 | 201 |

v2 against v1: 93 won, 61 lost, p = 0.012. The gain comes from fewer withheld answers, not from better routing.

**Safety problem.** v2 is worse than v1 for NSTEMI (80.1 against 88.1) and for unstable angina (below 7 against 28.9). It sent 116 of 149 patients with unstable angina to the low-risk node, whose text mentions discharge. Always choosing the most common diagnosis for each troponin state would route 70.8% of these cases correctly, more than either router.

## Limitations

1. The vignettes and rules were written by the developers with AI assistance, and no clinician has reviewed them. The same authors wrote the rules of v2 and Test B, so an independent test set is still needed.
2. Test A has 29 distinct symptom phrases, so its cases are not fully independent.
3. The graph has five nodes, and the language model has one billion parameters.
4. The guardrail and the adherence measure use the same term lists. Adherence shows that the terms are present, not that the advice is clinically correct.
5. The MIMIC-IV cases are templates with billing diagnoses as labels. They contain no STEMI or triage cases and no clinical notes.
