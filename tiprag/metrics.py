"""Outcome measures and statistics. Needs the SciSpaCy model en_ner_bc5cdr_md."""
import re
from functools import lru_cache

import numpy as np
import spacy
from scipy.stats import beta, binomtest

from .data import GRAPH, NODES
from .guardrail import normalise

nlp = spacy.load("en_ner_bc5cdr_md")  # chemicals and diseases
CLAIM_OVERLAP = 0.6


@lru_cache(maxsize=None)
def entities(text):
    return frozenset(normalise(e.text) for e in nlp(text).ents)


def entity_f1(response, node):
    """F1 between the entities of the response and those of the node text. Withheld or empty: 0."""
    found, reference = entities(response), entities(GRAPH[node]["text"])
    return 2 * len(found & reference) / (len(found) + len(reference)) if found else 0.0


def _stems(text):
    return {w[:6] for w in re.findall(r"[a-z]{3,}", normalise(text)) if w not in nlp.Defaults.stop_words}


def _numbers(text):
    return set(re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?m)^\s*\d+[.)]\s+", "", text)))


def claim_support(response, node, patient_text):
    """Share of sentences supported by the node text or the patient statement.

    A sentence counts if it has at least four content words. It is supported if at least 60% of these
    words, and all of its numbers, occur in the source. This is a lexical proxy and NOT FActScore.
    """
    source = GRAPH[node]["text"] + " " + patient_text
    words, numbers, supported = _stems(source), _numbers(source), []
    plain = re.sub(r"(?m)^\s*(\d+[.)]|[-*•])\s+", "", response.replace("**", ""))
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", plain):
        stems = _stems(sentence)
        if len(stems) >= 4:
            supported.append(len(stems & words) / len(stems) >= CLAIM_OVERLAP and _numbers(sentence) <= numbers)
    return float(np.mean(supported)) if supported else 0.0


def exact_interval(k, n):
    """Clopper-Pearson 95% interval in percent."""
    low = beta.ppf(.025, k, n - k + 1) if k else 0
    high = beta.ppf(.975, k + 1, n - k) if k < n else 1
    return [round(100 * float(x), 1) for x in (low, high)]


def mcnemar(a, b):
    """Paired comparison of two boolean arrays with McNemar's exact test."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    wins, losses = int((a & ~b).sum()), int((~a & b).sum())
    p = float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0
    return {"wins": wins, "losses": losses, "p": p}


def paired_difference(a, b, resamples, digits=2):
    """Mean difference in percentage points with a 95% bootstrap interval."""
    d = 100 * (np.asarray(a) - np.asarray(b))
    return [round(float(d.mean()), digits)] + np.percentile(d[resamples].mean(1), [2.5, 97.5]).round(digits).tolist()
