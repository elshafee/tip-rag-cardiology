"""WOA feature selection on the 400 training vignettes.

    python scripts/run_woa.py --seed 0

Seed 0 was fixed in advance for the main test; seeds 1 to 4 are a sensitivity check.
"""
import argparse
import json

import numpy as np
from sklearn.naive_bayes import GaussianNB

import _path  # noqa: F401
from tiprag.data import DATA, labels, phrase_groups, vignettes_a
from tiprag.woa import cv_accuracy, grouped_folds, select_features

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    seed = ap.parse_args().seed
    train = vignettes_a("train")
    X, y = np.load(DATA / "embeddings.npz")["a"][:400].astype("float64"), np.array(labels(train))
    folds = grouped_folds(y, np.array(phrase_groups(train)))
    mask, history = select_features(X, y, folds, seed=seed)
    stored = np.load(DATA / "woa_masks.npz")[f"seed_{seed}"]
    print(json.dumps({
        "seed": seed, "features": int(mask.sum()), "grouped_cv": round(history[-1], 4),
        "grouped_cv_all_768": round(cv_accuracy(X, y, folds), 4),
        "training_accuracy": round(float((GaussianNB().fit(X[:, mask], y).predict(X[:, mask]) == y).mean()), 4),
        "same_mask_as_data": bool((mask == stored).all())}))
