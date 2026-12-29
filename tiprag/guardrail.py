"""Dual-polarity guardrail: required terms, forbidden terms and response structure (Eq. 3 of the paper).

The guardrail works on the node chosen by the router. It cannot detect that the wrong node was
chosen, it ignores negation, and it does not check whether numbers are clinically correct.
"""
import re

from .data import GRAPH

SECTIONS = ["CLINICAL ASSESSMENT", "RECOMMENDED ACTIONS", "PROTOCOL BASIS"]
REFUSAL = re.compile(r"\bI (cannot|can't|can not|am unable to|'m unable to)\b", re.I)


def normalise(text):
    """Lower-case the text and turn hyphens, dashes and runs of white space into one space."""
    return re.sub(r"[\s\-\u2010-\u2015]+", " ", text.lower())


def has_term(term, text):
    """True if `term` occurs in `text` as whole words, ignoring case and hyphens."""
    return re.search(r"\b" + re.escape(normalise(term)), normalise(text)) is not None


def violations(response, node):
    """List every rule of `node` that `response` breaks. An empty list means the response is accepted.

    The messages are sent back to the language model as feedback, so their wording affects results.
    """
    found = [f"FORMAT: missing section {s}" for s in SECTIONS if s.lower() not in response.lower()]
    found += [f"CONTENT: missing required term '{t}'" for t in GRAPH[node]["required"] if not has_term(t, response)]
    found += [f"CONTENT: forbidden term '{t}' is present" for t in GRAPH[node]["forbidden"] if has_term(t, response)]
    if REFUSAL.search(response):
        found.append("STRUCTURE: refusal instead of a recommendation")
    return found


def adheres(response, node):
    """Protocol adherence: a non-empty response with no violation. Withheld responses are empty and fail."""
    return bool(response) and not violations(response, node)
