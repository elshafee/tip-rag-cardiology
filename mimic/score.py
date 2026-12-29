"""Aggregate results on the MIMIC-IV cases. Counts from 1 to 9 are printed as "<10".

    python mimic/score.py private/      # reads routes.json and answers.jsonl
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tiprag.data import read_jsonl  # noqa: E402
from tiprag.generation import final_text, first_draft  # noqa: E402
from tiprag.guardrail import adheres  # noqa: E402
from tiprag.metrics import entity_f1, exact_interval, mcnemar  # noqa: E402

SYSTEMS = {"baseline_plain": ("plain", first_draft, None), "baseline_prompt_1": ("base_p1", first_draft, None),
           "baseline_prompt_2": ("base_p2", first_draft, None), "tiprag_v1": ("v1", final_text, "v1"),
           "tiprag_v1_without_guardrail": ("v1", first_draft, "v1"), "tiprag_v2": ("v2", final_text, "v2"),
           "tiprag_v2_without_guardrail": ("v2", first_draft, "v2")}


def small(k):
    return "<10" if 0 < k < 10 else int(k)


def rate(k, n):
    """Percentage, hidden when either the count or its complement is below 10."""
    return "suppressed" if 0 < k < 10 or 0 < n - k < 10 else round(100 * k / n, 1)


def main(folder):
    data = json.loads((folder / "routes.json").read_text())
    saved = {r["key"]: r for r in read_jsonl(folder / "answers.jsonl")}
    ids, true, correct, out = data["ids"], np.array(data["true"]), {}, {}
    for name, (key, pick, route) in SYSTEMS.items():
        texts = [pick(saved[data["alias"][f"{i}|{key}"]]) for i in ids]
        ok = correct[name] = np.array([adheres(t, n) for t, n in zip(texts, true)])
        k, n = int(ok.sum()), len(ids)
        out[name] = {"adherence_correct": rate(k, n), "ci": exact_interval(k, n),
                     "f1": round(100 * float(np.mean([entity_f1(t, x) for t, x in zip(texts, true)])), 1),
                     "withheld": small(sum(not t for t in texts)),
                     "per_node": {x: rate(int(ok[true == x].sum()), int((true == x).sum())) for x in sorted(set(true))}}
        if route:
            nodes = np.array(data["routes"][route])
            out[name].update(routing=rate(int((nodes == true).sum()), n),
                             wrong_node_answers=small(sum(bool(t) and a != b for t, a, b in zip(texts, nodes, true))))
    for a, b in (("tiprag_v1", "baseline_prompt_1"), ("tiprag_v2", "tiprag_v1"), ("tiprag_v2", "baseline_prompt_2")):
        r = mcnemar(correct[a], correct[b])
        out[f"{a} vs {b}"] = {"wins": small(r["wins"]), "losses": small(r["losses"]), "p": r["p"]}
    return out


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=1))
