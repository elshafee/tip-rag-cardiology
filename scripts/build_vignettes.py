"""Rebuild both vignette sets from the phrase banks and check them against the files in data/.

    python scripts/build_vignettes.py
"""
import itertools
import json
import random

import _path  # noqa: F401
from tiprag.data import DATA, NODES, vignettes_a, vignettes_b


def build_a(banks, seed=20261225):
    """100 vignettes per node: 80 training, 20 test. Training and test never share a phrase."""
    rng, rows = random.Random(seed), []
    for split, n in (("train", 80), ("test", 20)):
        bank = banks[split]
        for node in NODES:
            combos = list(itertools.product(bank["open"], bank[node], bank["noise"]))
            rng.shuffle(combos)
            used, cap, k = {p: 0 for p in bank[node]}, -(-n // len(bank[node])), 0
            for opening, phrase, noise in combos:
                if k == n:
                    break
                if used[phrase] >= cap:
                    continue
                used[phrase] += 1
                k += 1
                rows.append({"id": f"{split}_{node}_{k:03d}", "split": split, "node": node, "phrase": phrase,
                             "text": " ".join(x for x in (opening, phrase, noise) if x)})
    return rows


def build_b(banks, seed=77):
    """100 vignettes with 100 different phrases, 20 per node."""
    rng, rows = random.Random(seed), []
    for node in NODES:
        for i, phrase in enumerate(banks[node]):
            parts = (rng.choice(banks["open"]), phrase, rng.choice(banks["noise"]))
            rows.append({"id": f"t2_{node}_{i:02d}", "node": node, "phrase": phrase, "text": " ".join(x for x in parts if x)})
    return rows


if __name__ == "__main__":
    a = json.loads((DATA / "phrases_a.json").read_text(encoding="utf-8"))
    b = json.loads((DATA / "phrases_b.json").read_text(encoding="utf-8"))
    assert build_a(a) == vignettes_a(), "Test A differs from data/vignettes_a.jsonl"
    assert build_b(b) == vignettes_b(), "Test B differs from data/vignettes_b.jsonl"
    train, test = ({r["phrase"] for r in vignettes_a(s)} for s in ("train", "test"))
    new = {r["phrase"] for r in vignettes_b()}
    print("identical to data/ | shared phrases: train/test A", len(train & test), "| A/B", len((train | test) & new))
    print("distinct phrases: train", len(train), "| test A", len(test), "| test B", len(new))
