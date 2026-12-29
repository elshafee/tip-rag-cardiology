"""Development of the revised router on the 500 vignettes of set A only. Test B is not used here.

    python scripts/develop_v2.py router    # phrase-grouped cross-validation of the candidate routers
    python scripts/develop_v2.py prompt    # choice between prompt 1 and prompt 2 on 50 development cases

The rules of version 2 were written while looking at these phrases, so their accuracy here is optimistic.
"""
import argparse
import json

import numpy as np

import _path  # noqa: F401
from tiprag.data import DATA, NODES, OUTPUTS, labels, phrase_groups, read_jsonl, vignettes_a


def router():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.naive_bayes import GaussianNB
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from tiprag.rules import remove_other_people, rule_v1, rule_v2
    rows, emb = vignettes_a(), np.load(DATA / "embeddings.npz")
    y, groups = np.array(labels(rows)), np.array(phrase_groups(rows))
    raw, cleaned = emb["a"].astype("float64"), emb["a_cleaned"].astype("float64")
    words = np.array([remove_other_people(r["text"]) for r in rows])
    lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))
    tfidf = lambda: make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(C=10, max_iter=2000))
    models = {"Naive Bayes, raw text": (GaussianNB, raw), "Naive Bayes, cleaned": (GaussianNB, cleaned),
              "Logistic regression, raw text": (lr, raw), "Logistic regression, cleaned": (lr, cleaned),
              "TF-IDF logistic regression": (tfidf, words)}
    rules = {"no rules": [None] * len(rows), "rules 1": [rule_v1(r["text"]) for r in rows], "rules 2": [rule_v2(r["text"]) for r in rows]}
    scores = {}
    for seed in range(3):
        folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(y, y, groups))
        for name, (make, X) in models.items():
            p = np.zeros((len(rows), len(NODES)))
            for a, b in folds:
                p[b] = make().fit(X[a], y[a]).predict_proba(X[b])
            for rule_name, fired in rules.items():
                pred = np.array([NODES.index(k) if k else p[i].argmax() for i, k in enumerate(fired)])
                scores.setdefault((name, rule_name), []).append((pred == y).mean())
    for (name, rule_name), s in scores.items():
        print(f"{name:32s}{rule_name:10s}{100 * np.mean(s):6.1f}")


def prompt():
    from tiprag.generation import first_draft
    from tiprag.guardrail import adheres
    from tiprag.metrics import entity_f1
    node, score = {r["id"]: r["node"] for r in vignettes_a()}, {1: [], 2: []}
    for record in read_jsonl(OUTPUTS / "development" / "prompt_answers.jsonl"):
        case, version = record["key"].split("|")
        text = first_draft(record)
        score[int(version)].append((entity_f1(text, node[case]), adheres(text, node[case])))
    mean = {v: np.mean(np.array(s, float), 0).tolist() for v, s in score.items()}
    # rule fixed in advance: prompt 2 needs a higher F1 and an adherence that is not lower
    chosen = 2 if mean[2][0] > mean[1][0] and mean[2][1] >= mean[1][1] else 1
    print(json.dumps({"chosen_prompt": chosen, "mean_f1_and_adherence": mean}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["router", "prompt"])
    {"router": router, "prompt": prompt}[ap.parse_args().step]()
