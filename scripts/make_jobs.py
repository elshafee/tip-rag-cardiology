"""Route the test cases and write one generation job per system and case.

    python scripts/make_jobs.py test_a
    python scripts/make_jobs.py test_b

Writes outputs/<test>/routes.json and outputs/<test>/jobs.jsonl.
"""
import argparse
import json

import numpy as np

import _path  # noqa: F401
from tiprag.data import DATA, GRAPH, OUTPUTS, labels, vignettes_a, vignettes_b, write_jsonl
from tiprag.retrieval import guideline_chunks, top1
from tiprag.routing import RouterV1, RouterV2


def load():
    emb = {k: v.astype("float64") for k, v in np.load(DATA / "embeddings.npz").items()}
    return emb, np.load(DATA / "woa_masks.npz"), guideline_chunks()


def job(key, case, context, mode, node, prompt=1):
    return {"key": key, "text": case["text"], "context": context, "mode": mode, "node": node, "prompt": prompt}


def fit_v1(emb, mask):
    return RouterV1(mask).fit(emb["a"][:400], np.array(labels(vignettes_a("train"))))


def test_a():
    """Baselines, TIP-RAG, the ablations and WOA seeds 1 to 4 on the 100 held-out vignettes of set A."""
    emb, masks, chunks = load()
    cases, X = vignettes_a("test"), emb["a"][400:]
    texts = [c["text"] for c in cases]
    main, all_dims = fit_v1(emb, masks["seed_0"]), fit_v1(emb, np.ones(768, bool))
    routes = {"tiprag": main.route(X, texts), "without_rules": main.route(X, texts, use_rules=False),
              "without_woa": all_dims.route(X, texts)}
    for s in range(1, 5):
        routes[f"woa_seed_{s}"] = fit_v1(emb, masks[f"seed_{s}"]).route(X, texts)
    intent = {"nb_woa": main.intent(X), "nb_all_768": all_dims.intent(X)}
    chunk = top1(X, emb["chunks"], chunks)
    jobs = {}
    for i, c in enumerate(cases):
        for mode in ("plain", "fmt"):
            jobs[f"{c['id']}|{mode}"] = job(f"{c['id']}|{mode}", c, chunks[chunk[i]], mode, c["node"])
        for nodes in routes.values():  # systems that chose the same node share one answer
            key = f"{c['id']}|guard|{nodes[i]}"
            jobs[key] = job(key, c, GRAPH[nodes[i]]["text"], "guard", nodes[i])
    return cases, routes, intent, chunk, list(jobs.values())


def test_b():
    """Both baselines, the first version and the revised version on the 100 vignettes of set B."""
    emb, masks, chunks = load()
    cases = vignettes_b()
    texts = [c["text"] for c in cases]
    v1 = fit_v1(emb, masks["seed_0"])
    v2 = RouterV2().fit(emb["a_cleaned"], labels(vignettes_a()))  # all 500 vignettes of set A are development data now
    routes = {"v1": v1.route(emb["b"], texts), "v2": v2.route(emb["b_cleaned"], texts)}
    intent = {"v1": v1.intent(emb["b"]), "v2": v2.intent(emb["b_cleaned"])}
    chunk, jobs = top1(emb["b"], emb["chunks"], chunks), []
    prompt_v2 = json.loads((OUTPUTS / "development" / "prompt_choice.json").read_text())["chosen_prompt"]
    for i, c in enumerate(cases):
        n1, n2 = routes["v1"][i], routes["v2"][i]
        jobs += [job(f"{c['id']}|base_p1", c, chunks[chunk[i]], "fmt", c["node"], 1),
                 job(f"{c['id']}|base_p2", c, chunks[chunk[i]], "fmt", c["node"], 2),
                 job(f"{c['id']}|v1", c, GRAPH[n1]["text"], "guard", n1, 1),
                 job(f"{c['id']}|v2", c, GRAPH[n2]["text"], "guard", n2, prompt_v2)]
    return cases, routes, intent, chunk, jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("test", choices=["test_a", "test_b"])
    name = ap.parse_args().test
    cases, routes, intent, chunk, jobs = {"test_a": test_a, "test_b": test_b}[name]()
    true = [c["node"] for c in cases]
    out = {"ids": [c["id"] for c in cases], "true": true, "routes": routes, "intent": intent, "chunk": chunk}
    (OUTPUTS / name / "routes.json").write_text(json.dumps(out))
    write_jsonl(OUTPUTS / name / "jobs.jsonl", jobs)
    print(len(jobs), "jobs")
    for kind in ("routes", "intent"):
        for system, nodes in out[kind].items():
            print(f"{kind:7s}{system:15s}{sum(a == b for a, b in zip(nodes, true)):4d} / {len(true)} correct")
