# TIP-RAG

Code, synthetic test cases and saved answers for the paper

> A. K. Elshafee, M. M. Abdelsalam and M. K. Hassan, "TIP-RAG: Deterministic Taxonomic Routing for Hallucination Mitigation in Generative Cardiology Decision Support," MASTER 2027.

TIP-RAG answers questions about acute chest pain with a small local language model. It does not search a guideline by similarity. It **routes** each patient statement to one node of a five-node guideline graph, gives the model only the text of that node, and **checks** the answer before it is delivered.

> [!WARNING]
> **Research code. Not approved for clinical use.** The test cases in this repository are synthetic, no clinician has validated them, and the guideline text is a short paraphrase. On MIMIC-IV cases the revised system sent 116 of 149 patients with unstable angina to the low-risk pathway, which is a dangerous error.

## How it works

```mermaid
flowchart LR
    A[Patient statement] --> B[Router<br/>text rules, then classifier]
    B --> C[One guideline node<br/>of five]
    C --> D[Llama-3.2-1B-Instruct]
    D --> E{Guardrail<br/>required terms, forbidden terms, format}
    E -- passes --> F[Answer]
    E -- fails, up to 3 attempts --> D
    E -- still fails --> G[Withheld]
```

There are two versions. Both use the same guardrail and language model.

| | First version (v1) | Revised version (v2) |
|---|---|---|
| Rules | phrase lists | ordered patterns that handle negation, pending tests and other people |
| Classifier | Naive Bayes on features chosen by the Whale Optimization Algorithm (WOA), fused with XGBoost | logistic regression on all 768 PubMedBERT dimensions |
| Prompt | 1 | 2: also asks the model to copy every recommendation |

The guardrail works on the node that the router chose. **It cannot detect a wrong route.** See [docs/METHOD.md](docs/METHOD.md).

## Main results

Protocol adherence against the **correct** node, in percent. An answer that fits the wrong node counts as a failure, and so does a withheld answer.

| System | Test A, n = 100 | Test B, n = 100 | MIMIC-IV, n = 600 |
|---|---|---|---|
| Similarity retrieval, plain prompt | 0 | – | 0 |
| Similarity retrieval, same format | 12 | 19 | 17.5 |
| Similarity retrieval, prompt 2 | – | 24 | 36.2 |
| TIP-RAG v1 | 55 | 52 | 60.8 |
| TIP-RAG v2 | – | **91** | **66.2** |

All tables, intervals and limitations are in [docs/RESULTS.md](docs/RESULTS.md). WOA showed no measurable benefit (p = 0.22).

## Quick check: recompute the results in about one minute

The saved answers are included, so no language model or GPU is needed.

```bash
python3.11 -m venv .venv-score && . .venv-score/bin/activate
pip install -r requirements/scoring.txt
python scripts/score.py test_a
python scripts/score.py test_b
python scripts/score.py sensitivity
```

Each command prints the results and ends with `Identical to outputs/...` if they match the included summary.

## Full pipeline

Use **three separate environments** with Python 3.11. PyTorch and XGBoost should not run in the same process, and SciSpaCy needs its own versions.

| Environment | Install | Used for |
|---|---|---|
| `.venv-route` | `requirements/routing.txt` | embeddings, WOA, routing, jobs |
| `.venv-llm` | `requirements/generation.txt` | answers |
| `.venv-score` | `requirements/scoring.txt` | scoring |

| Step | Command | Environment | Output |
|---|---|---|---|
| 1. Check the vignettes | `python scripts/build_vignettes.py` | any | compares with `data/` |
| 2. Embeddings (optional, included) | `python scripts/embed.py --check` | route | `data/embeddings.npz` |
| 3. WOA (optional, included) | `python scripts/run_woa.py --seed 0` | route | compares with `data/woa_masks.npz` |
| 4. Route the cases | `python scripts/make_jobs.py test_a` | route | `routes.json`, `jobs.jsonl` |
| 5. Generate answers | `python scripts/generate.py outputs/test_a/jobs.jsonl my_answers.jsonl --model MODEL.gguf` | llm | `my_answers.jsonl` |
| 6. Score them | `python scripts/score.py test_a --answers my_answers.jsonl` | score | printed |

Replace `test_a` with `test_b` for the second test. Development of v2 is in `scripts/develop_v2.py`. The files in `outputs/` are the answers and summaries behind the paper: write your own runs somewhere else.

### Language model

Llama-3.2-1B-Instruct in GGUF format, Q4_K_M quantisation. The weights are **not** included; they are covered by Meta's Llama 3.2 licence. The file we used has 807,694,464 bytes and this SHA-256:

```
6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83
```

### What is reproducible

| Part | Reproducible? |
|---|---|
| Vignettes, WOA mask (seed 0), routes, jobs, and scores from the saved answers | Yes, the same results |
| Embeddings | Yes, to about 2 × 10⁻⁶ |
| **Text of new answers** | **No.** The wording changes even with the same model file, library version and seed |

We generated the 100 development answers again on the same computer a few days later. Only 19 had the same text, but the results were close: adherence was 72% instead of 66% with prompt 1 (p = 0.55) and 76% instead of 72% with prompt 2 (p = 0.69). We did not find the cause. Expect a new run of Test A or Test B to differ by a few points from the tables. The numbers in the paper come from the saved answers in `outputs/`.

## MIMIC-IV

**This repository contains no MIMIC-IV data**: no case texts, routes, answers or embeddings. The scripts in `mimic/` rebuild the 600 cases from your own copy. You need credentialed access to [MIMIC-IV v3.1](https://physionet.org/content/mimiciv/3.1/) and must follow its Data Use Agreement.

```bash
pip install -r requirements/mimic.txt
python mimic/build_cases.py --mimic /path/to/mimic-iv-3.1 --out private/cases.jsonl
python mimic/make_jobs.py --embed private/        # route environment
python mimic/make_jobs.py private/                # route environment
python scripts/generate.py private/jobs.jsonl private/answers.jsonl --model MODEL.gguf
python mimic/score.py private/                    # scoring environment, aggregates only
```

Keep everything in `private/`, which git ignores. Do not send case texts or answers to an online service.

## Folders

| Path | Content |
|---|---|
| `tiprag/` | the method: `rules.py`, `woa.py`, `routing.py`, `retrieval.py`, `embedding.py`, `generation.py`, `guardrail.py`, `metrics.py` |
| `scripts/` | one script for each step above |
| `mimic/` | code to repeat the MIMIC-IV analysis locally |
| `data/` | guideline graph, synthetic vignettes, embeddings, WOA masks ([docs/DATA.md](docs/DATA.md)) |
| `outputs/` | routes, saved answers and summaries of the synthetic tests |
| `docs/` | method, data dictionary, protocol, results |
| `tests/` | `python -m unittest discover tests` |

## Licence and citation

The code is under the [MIT licence](LICENSE). Please cite the paper; see [CITATION.cff](CITATION.cff). The node texts are short paraphrases of the 2023 ESC Guidelines for acute coronary syndromes ([doi:10.1093/eurheartj/ehad191](https://doi.org/10.1093/eurheartj/ehad191)). Read the guideline itself for clinical decisions.
