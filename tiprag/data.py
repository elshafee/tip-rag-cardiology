"""Paths, the guideline graph, and the synthetic vignettes."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"

GRAPH = json.loads((DATA / "graph.json").read_text(encoding="utf-8"))["nodes"]
NODES = list(GRAPH)  # the order fixes the class index used by every classifier


def read_jsonl(path):
    """Read a JSON Lines file into a list of dictionaries."""
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def write_jsonl(path, rows):
    """Write dictionaries to a JSON Lines file, one per line."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def vignettes_a(split=None):
    """The 500 vignettes behind Test A. `split` is "train" (400), "test" (100) or None (all)."""
    rows = read_jsonl(DATA / "vignettes_a.jsonl")
    return [r for r in rows if split in (None, r["split"])]


def vignettes_b():
    """The 100 vignettes of Test B, written and locked before the router was revised."""
    return read_jsonl(DATA / "vignettes_b.jsonl")


def labels(rows):
    """Class index of the true node of each vignette."""
    return [NODES.index(r["node"]) for r in rows]


def phrase_groups(rows):
    """Integer group per symptom phrase, so that cross-validation never splits a phrase."""
    phrases = sorted({r["phrase"] for r in rows})
    return [phrases.index(r["phrase"]) for r in rows]
