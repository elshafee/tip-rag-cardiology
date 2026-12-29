"""Prompts and the generate, check, regenerate loop with a local Llama model."""
from .guardrail import violations

MAX_ATTEMPTS = 3
FORMAT = ("Answer in exactly three sections with these headings:\n"
          "CLINICAL ASSESSMENT:\nRECOMMENDED ACTIONS:\nPROTOCOL BASIS:\n")
COPY_EVERYTHING = (
    "In RECOMMENDED ACTIONS, list every recommendation from the guideline context, one per line. "
    "Keep drug names, doses, times and numbers exactly as written. Do not add anything that is not in the context. "
    "In PROTOCOL BASIS, name the guideline condition from the context.\n")
GENERIC_FEEDBACK = ["The draft did not follow the guideline context or the required format."]


def build_prompt(job, feedback=None):
    """Prompt of one job.

    `job["mode"]` is "plain" (no format instructions), "fmt" (format instructions) or "guard" (format
    instructions, and the answer is checked). `job["prompt"]` is 1 or 2; version 2 also asks the model
    to copy every recommendation. The scored terms are never listed in the prompt.
    """
    text = ("You support a cardiology clinician. Use only the guideline context.\n\nGuideline context:\n"
            + job["context"] + "\n\nPatient statement:\n" + job["text"] + "\n\n")
    if job["mode"] != "plain":
        text += FORMAT
    if job.get("prompt", 1) == 2:
        text += COPY_EVERYTHING
    text += "Give the recommendation for the clinician in under 200 words."
    if feedback:
        text += "\n\nYour previous draft was rejected. Fix these problems:\n- " + "\n- ".join(feedback)
    return text


def load_model(path):
    from llama_cpp import Llama
    return Llama(str(path), n_ctx=3072, n_gpu_layers=-1, verbose=False)


def answer(llm, job, generic_feedback=False):
    """Generate one answer. In "guard" mode, retry up to three times and withhold what still fails."""
    guarded = job["mode"] == "guard"
    tries, feedback = [], None
    for attempt in range(MAX_ATTEMPTS if guarded else 1):
        llm.reset()
        reply = llm.create_chat_completion([{"role": "user", "content": build_prompt(job, feedback)}],
                                           temperature=0.1, max_tokens=400, seed=1000 + attempt)
        text = reply["choices"][0]["message"]["content"]
        found = violations(text, job["node"]) if guarded else []
        tries.append({"text": text, "viol": found})
        if not found:
            break
        feedback = GENERIC_FEEDBACK if generic_feedback else found
    return {"key": job["key"], "withheld": bool(tries[-1]["viol"]), "tries": tries}


def final_text(record):
    """The delivered answer, or an empty string if it was withheld."""
    return "" if record["withheld"] else record["tries"][-1]["text"]


def first_draft(record):
    """The first attempt, which is what a system without the guardrail would deliver."""
    return record["tries"][0]["text"]
