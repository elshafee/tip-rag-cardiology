"""Answer the jobs with a local Llama-3.2-1B-Instruct model (GGUF, Q4_K_M).

    python scripts/generate.py outputs/test_a/jobs.jsonl my_answers.jsonl --model MODEL.gguf [--limit 5]

Runs can be interrupted and restarted: answered keys are skipped. Do not write over the included
answers.jsonl files, which are the ones reported in the paper.
--generic-feedback repeats the sensitivity test in which the retry message does not name the missing terms.
"""
import argparse
import json
from pathlib import Path

import _path  # noqa: F401
from tiprag.data import read_jsonl
from tiprag.generation import answer, load_model

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs")
    ap.add_argument("out")
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, help="answer only the first N jobs")
    ap.add_argument("--generic-feedback", action="store_true")
    args = ap.parse_args()
    jobs = read_jsonl(args.jobs)[:args.limit]
    done = {r["key"] for r in read_jsonl(args.out)} if Path(args.out).exists() else set()
    llm = load_model(args.model)
    with open(args.out, "a", encoding="utf-8") as handle:
        for i, j in enumerate(jobs, 1):
            if j["key"] not in done:
                handle.write(json.dumps(answer(llm, j, args.generic_feedback)) + "\n")
                handle.flush()
                print(f"{i}/{len(jobs)}", j["key"], flush=True)
