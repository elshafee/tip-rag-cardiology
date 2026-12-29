"""Recompute data/embeddings.npz with PubMedBERT (optional: the file is included).

    python scripts/embed.py [--check]

--check compares with the included file instead of replacing it.
"""
import argparse

import numpy as np

import _path  # noqa: F401
from tiprag.data import DATA, vignettes_a, vignettes_b
from tiprag.embedding import embed
from tiprag.retrieval import guideline_chunks
from tiprag.rules import remove_other_people

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    a, b = [r["text"] for r in vignettes_a()], [r["text"] for r in vignettes_b()]
    new = {
        "a": embed(a), "b": embed(b), "chunks": embed(guideline_chunks()),
        "a_cleaned": embed([remove_other_people(t) for t in a]), "b_cleaned": embed([remove_other_people(t) for t in b]),
    }
    if args.check:
        old = np.load(DATA / "embeddings.npz")
        for k, v in new.items():
            print(f"{k:10s} largest absolute difference {np.abs(v - old[k]).max():.2e}")
    else:
        np.savez_compressed(DATA / "embeddings.npz", **{k: v.astype("float32") for k, v in new.items()})
