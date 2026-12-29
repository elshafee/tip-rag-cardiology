"""Recompute the reported results from the saved answers.

    python scripts/score.py test_a
    python scripts/score.py test_b
    python scripts/score.py sensitivity      # WOA seeds, generic feedback, phrase-level bootstrap (Test A)

--answers FILE scores other answers, --save rewrites outputs/<test>/summary.json. By default the
result is compared with the included summary.
"""
import argparse
import json

import numpy as np

import _path  # noqa: F401
from tiprag.data import NODES, OUTPUTS, read_jsonl, vignettes_a, vignettes_b
from tiprag.generation import final_text, first_draft
from tiprag.guardrail import adheres
from tiprag.metrics import claim_support, entity_f1, exact_interval, mcnemar, paired_difference


def answers(path):
    return {r["key"]: r for r in read_jsonl(path)}


def measure(texts, true, routed, patient):
    """Per-case outcomes of one system. `routed` is None for the baselines."""
    return {
        "correct": np.array([adheres(t, n) for t, n in zip(texts, true)]),
        "selected": None if routed is None else np.array([adheres(t, n) for t, n in zip(texts, routed)]),
        "f1": np.array([entity_f1(t, n) for t, n in zip(texts, true)]),
        "claims": np.array([claim_support(t, n, p) if t else 0.0 for t, n, p in zip(texts, true, patient)]),
        "withheld": sum(not t for t in texts),
        "wrong": None if routed is None else sum(bool(t) and r != n for t, r, n in zip(texts, routed, true)),
        "routing": None if routed is None else sum(r == n for r, n in zip(routed, true)),
    }


def describe(m):
    """Summary of one system in percent. Withheld answers score 0 on every measure."""
    n, k = len(m["correct"]), int(m["correct"].sum())
    out = {"adherence_correct": round(100 * k / n, 1), "ci": exact_interval(k, n), "f1": round(100 * m["f1"].mean(), 1),
           "claim_support": round(100 * m["claims"].mean(), 1), "withheld": m["withheld"]}
    if m["selected"] is not None:
        out.update(adherence_selected=round(100 * m["selected"].mean(), 1), routing_correct=m["routing"],
                   wrong_node_answers=m["wrong"])
    return out


def compare(systems, pairs, seed=0):
    n = len(next(iter(systems.values()))["correct"])
    resamples = np.random.default_rng(seed).integers(0, n, (10000, n))
    return {f"{a} vs {b}": {**mcnemar(systems[a]["correct"], systems[b]["correct"]),
                            "f1_difference": paired_difference(systems[a]["f1"], systems[b]["f1"], resamples)}
            for a, b in pairs}


def test_a(path):
    routes, saved = json.loads((OUTPUTS / "test_a" / "routes.json").read_text()), answers(path)
    ids, true = routes["ids"], routes["true"]
    patient = {c["id"]: c["text"] for c in vignettes_a("test")}
    patient = [patient[i] for i in ids]
    guarded = lambda system: [saved[f"{i}|guard|{n}"] for i, n in zip(ids, routes["routes"][system])]
    systems = {f"baseline_{m}": measure([first_draft(saved[f"{i}|{m}"]) for i in ids], true, None, patient) for m in ("plain", "fmt")}
    r = routes["routes"]
    systems["tiprag"] = measure([final_text(a) for a in guarded("tiprag")], true, r["tiprag"], patient)
    systems["without_guardrail"] = measure([first_draft(a) for a in guarded("tiprag")], true, r["tiprag"], patient)
    for s in ("without_woa", "without_rules"):
        systems[s] = measure([final_text(a) for a in guarded(s)], true, r[s], patient)
    pairs = [("tiprag", "baseline_plain"), ("tiprag", "baseline_fmt"), ("tiprag", "without_guardrail"),
             ("tiprag", "without_woa"), ("tiprag", "without_rules"), ("without_guardrail", "baseline_fmt")]
    right = np.array([a == b for a, b in zip(r["tiprag"], true)])
    return {"systems": {k: describe(v) for k, v in systems.items()}, "comparisons": compare(systems, pairs),
            "adherent_when_routed_correctly": [int(systems["tiprag"]["correct"][right].sum()), int(right.sum())],
            "intent_accuracy": {k: sum(a == b for a, b in zip(v, true)) for k, v in routes["intent"].items()},
            "routing_correct_per_node": {n: sum(a == b == n for a, b in zip(r["tiprag"], true)) for n in NODES}}


def test_b(path):
    routes, saved = json.loads((OUTPUTS / "test_b" / "routes.json").read_text()), answers(path)
    ids, true, r = routes["ids"], routes["true"], routes["routes"]
    patient = {c["id"]: c["text"] for c in vignettes_b()}
    patient = [patient[i] for i in ids]
    get = lambda name, pick: [pick(saved[f"{i}|{name}"]) for i in ids]
    systems = {"baseline_prompt_1": measure(get("base_p1", first_draft), true, None, patient),
               "baseline_prompt_2": measure(get("base_p2", first_draft), true, None, patient),
               "tiprag_v1": measure(get("v1", final_text), true, r["v1"], patient),
               "tiprag_v2": measure(get("v2", final_text), true, r["v2"], patient),
               "tiprag_v2_without_guardrail": measure(get("v2", first_draft), true, r["v2"], patient)}
    pairs = [("tiprag_v2", "tiprag_v1"), ("tiprag_v2", "baseline_prompt_1"), ("tiprag_v2", "baseline_prompt_2"),
             ("tiprag_v1", "baseline_prompt_1"), ("tiprag_v2", "tiprag_v2_without_guardrail")]
    return {"systems": {k: describe(v) for k, v in systems.items()}, "comparisons": compare(systems, pairs)}


def sensitivity(path):
    """Exploratory checks added after the Test A results were seen."""
    routes, saved = json.loads((OUTPUTS / "test_a" / "routes.json").read_text()), answers(path)
    ids, true, r = routes["ids"], routes["true"], routes["routes"]
    delivered = lambda s: [final_text(saved[f"{i}|guard|{n}"]) for i, n in zip(ids, r[s])]
    correct = lambda texts: np.array([adheres(t, n) for t, n in zip(texts, true)])
    out = {"woa_seeds": {}}
    for s in ["tiprag"] + [f"woa_seed_{k}" for k in range(1, 5)] + ["without_woa"]:
        ok = correct(delivered(s))
        out["woa_seeds"][s] = {"routing_correct": sum(a == b for a, b in zip(r[s], true)), "adherence_correct": int(ok.sum()),
                               "vs_without_woa": mcnemar(ok, correct(delivered("without_woa")))}
    generic = {x["key"]: x["text"] for x in read_jsonl(OUTPUTS / "test_a" / "generic_feedback.jsonl")}
    keys = [f"{i}|guard|{n}" for i, n in zip(ids, r["tiprag"])]
    ok = correct([generic.get(k, first_draft(saved[k])) for k in keys])
    out["generic_feedback"] = {"retried": len(generic), "adherence_correct": int(ok.sum()),
                               "named_vs_generic": mcnemar(correct(delivered("tiprag")), ok)}
    # resample the 29 or so distinct symptom phrases instead of the 100 cases
    phrase = {c["id"]: c["phrase"] for c in vignettes_a("test")}
    phrase = np.array([phrase[i] for i in ids])
    members, rng = [np.where(phrase == p)[0] for p in sorted(set(phrase))], np.random.default_rng(0)

    def interval(v):
        k = len(members)
        means = [v[np.concatenate([members[j] for j in rng.integers(0, k, k)])].mean() for _ in range(10000)]
        return np.percentile(100 * np.array(means), [2.5, 97.5]).round(1).tolist()

    tip = correct(delivered("tiprag")).astype(float)
    f1 = np.array([entity_f1(t, n) for t, n in zip(delivered("tiprag"), true)])
    out["phrase_bootstrap"] = {"phrases": len(members), "tiprag_adherence": interval(tip)}
    for m in ("plain", "fmt"):
        base = [first_draft(saved[f"{i}|{m}"]) for i in ids]
        out["phrase_bootstrap"][f"vs_baseline_{m}"] = {
            "adherence_difference": interval(tip - correct(base)),
            "f1_difference": interval(f1 - np.array([entity_f1(t, n) for t, n in zip(base, true)]))}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("test", choices=["test_a", "test_b", "sensitivity"])
    ap.add_argument("--answers")
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    folder = OUTPUTS / ("test_b" if args.test == "test_b" else "test_a")
    result = {"test_a": test_a, "test_b": test_b, "sensitivity": sensitivity}[args.test](args.answers or folder / "answers.jsonl")
    print(json.dumps(result, indent=1))
    target = folder / ("sensitivity.json" if args.test == "sensitivity" else "summary.json")
    if args.save:
        target.write_text(json.dumps(result, indent=1) + "\n")
    elif not args.answers:
        same = json.loads(target.read_text()) == json.loads(json.dumps(result))
        print("Identical to", target.relative_to(OUTPUTS.parent) if same else f"DIFFERENT from {target}")
