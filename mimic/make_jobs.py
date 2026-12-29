"""Route the MIMIC-IV cases with both routers and write the generation jobs.

    python mimic/make_jobs.py --embed private/      # PubMedBERT, in its own process
    python mimic/make_jobs.py private/

Cases with the same text, context and prompt give the same answer, so each is generated once and
`alias` in routes.json points every case to its answer.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from tiprag.data import GRAPH, labels, read_jsonl, vignettes_a, write_jsonl  # noqa: E402


def embed_cases(folder):
    from tiprag.embedding import embed
    from tiprag.rules import remove_other_people
    texts = [c["text"] for c in read_jsonl(folder / "cases.jsonl")]
    np.savez(folder / "embeddings.npz", raw=embed(texts), cleaned=embed([remove_other_people(t) for t in texts]))


def main(folder):
    from make_jobs import fit_v1, job, load
    from tiprag.retrieval import top1
    from tiprag.routing import RouterV2
    cases, X = read_jsonl(folder / "cases.jsonl"), {k: v.astype("float64") for k, v in np.load(folder / "embeddings.npz").items()}
    texts, (emb, masks, chunks) = [c["text"] for c in cases], load()
    v1 = fit_v1(emb, masks["seed_0"])
    routes = {"v1": v1.route(X["raw"], texts), "v1_without_rules": v1.route(X["raw"], texts, use_rules=False),
              "v2": RouterV2().fit(emb["a_cleaned"], labels(vignettes_a())).route(X["cleaned"], texts)}
    chunk, unique, alias = top1(X["raw"], emb["chunks"], chunks), {}, {}
    for i, c in enumerate(cases):
        context, n1, n2 = chunks[chunk[i]], routes["v1"][i], routes["v2"][i]
        for j in (job(f"{c['id']}|plain", c, context, "plain", c["node"], 1), job(f"{c['id']}|base_p1", c, context, "fmt", c["node"], 1),
                  job(f"{c['id']}|base_p2", c, context, "fmt", c["node"], 2), job(f"{c['id']}|v1", c, GRAPH[n1]["text"], "guard", n1, 1),
                  job(f"{c['id']}|v2", c, GRAPH[n2]["text"], "guard", n2, 2)):
            alias[j["key"]] = unique.setdefault((j["text"], j["context"], j["mode"], j["prompt"]), j)["key"]
    (folder / "routes.json").write_text(json.dumps({"ids": [c["id"] for c in cases], "true": [c["node"] for c in cases],
                                                    "routes": routes, "alias": alias}))
    write_jsonl(folder / "jobs.jsonl", unique.values())
    print(len(alias), "answers needed,", len(unique), "to generate")


if __name__ == "__main__":
    if sys.argv[1] == "--embed":
        embed_cases(Path(sys.argv[2]))
    else:
        main(Path(sys.argv[1]))
