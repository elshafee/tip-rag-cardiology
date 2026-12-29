"""Clinical text rules of both router versions. A rule returns a node name, or None if it does not decide."""
import re

# ---------------------------------------------------------------- first version (Test A)
STEMI_PHRASES = [
    "st elevation", "st-elevation", "stemi", "widow maker", "elephant", "crushing", "worst chest pain", "worst pain",
    "left arm numb", "arm is numb", "arm went numb", "jaw pain", "jaw hurts", "soaked in sweat", "nearly passed out",
    "vice grip", "stabbed in the chest", "heart attack",
]
HIGH_RISK_PHRASES = [
    "grace score", "high risk", "diabetic", "elderly", "prior heart attack", "prior stent", "had two stents",
    "bypass surgery", "on dialysis", "dialysis", "renal",
]
NEGATIVE_TEST_PHRASES = [
    "troponin negative", "tests are all clear", "tests came back", "blood test", "test came back", "ecg is normal",
    "ecg normal", "results are clear", "all clear", "ruled out",
]
NEGATIVE_TROPONIN = re.compile(r"troponins?( \w+){0,3} (negative|normal|clear|fine)|(negative|normal) troponin")


def rule_v1(text):
    """Return a node only when exactly one of the three branch conditions holds."""
    text = text.lower()
    stemi = any(p in text for p in STEMI_PHRASES)
    raised_troponin = "troponin" in text and not NEGATIVE_TROPONIN.search(text)
    high_risk = raised_troponin or any(p in text for p in HIGH_RISK_PHRASES)
    negative = any(p in text for p in NEGATIVE_TEST_PHRASES) or bool(NEGATIVE_TROPONIN.search(text))
    branches = [("stemi_suspected", stemi), ("nstemi_high_risk", high_risk), ("nstemi_low_risk", negative)]
    hits = [node for node, holds in branches if holds]
    return hits[0] if len(hits) == 1 else None


# ---------------------------------------------------------------- revised version (Test B)
OTHER_PERSON = re.compile(
    r"\b(my|a|our) (dad|mum|mother|father|brother|sister|uncle|aunt|friend|neighbou?r|wife|husband|son|grand\w+)\b"
    r".*\b(had|has|got|died|made|is typing)\b|\bread online\b", re.I)
NO_ST_ELEVATION = re.compile(
    r"\b(no|not|without|isn't|wasn't|ruled out|non)\b[\w\s,']{0,20}?[\s-](st[- ]elevation|stemi)"
    r"|\bnstemi|\bnste\b|non-?st", re.I)
ST_ELEVATION = re.compile(r"st[- ]elevation|\bstemi\b|raised st\b|st segments? (are|is) (raised|up)", re.I)
_MARKER = r"(troponins?|enzymes?|blood tests?|bloods|lab)"
RAISED_MARKER = re.compile(
    _MARKER + r"[^.]{0,45}\b(high|higher|raised|elevated|positive|up|above|climbing|rising)\b"
    r"|\b(high|raised|elevated|positive|rising) troponin", re.I)
HIGH_RISK = re.compile(r"\bnstemi\b|high[- ]risk", re.I)
GRACE_SCORE = re.compile(r"grace\D{0,25}(\d{2,3})", re.I)
NEGATIVE_TESTS = re.compile(
    r"(troponins?|tests?|bloods|results|ecg|enzymes?)[^.]{0,40}\b(normal|negative|clear|fine)\b"
    r"|\b(normal|negative) (troponin|ecg)|all clear|low[- ]risk|grace score is low|heart attack was ruled out"
    r"|found nothing|don't show a heart attack", re.I)
PENDING = re.compile(
    r"\b(waiting|pending|not back|still to come|took blood|sent off|more tests|want to repeat)\b", re.I)
ECG_CHANGE = re.compile(
    r"st depression|t[- ]waves?|unstable angina|ecg[^.]{0,30}(abnormal|not clear|isn't normal|a bit off)", re.I)


def remove_other_people(text):
    """Drop sentences about relatives, friends or things read online. Keep the text if nothing would be left."""
    kept = [s for s in re.split(r"(?<=[.!?])\s+", text) if not OTHER_PERSON.search(s)]
    return " ".join(kept) or text


def rule_v2(text):
    """Check the branches in order of urgency: STEMI, high risk, suspected NSTE-ACS, low risk."""
    text = remove_other_people(text)
    grace = GRACE_SCORE.search(text)
    if ST_ELEVATION.search(NO_ST_ELEVATION.sub(" ", text)):
        return "stemi_suspected"
    if HIGH_RISK.search(text) or RAISED_MARKER.search(text) or (grace and int(grace[1]) > 140):
        return "nstemi_high_risk"
    if PENDING.search(text) or ECG_CHANGE.search(text) or NO_ST_ELEVATION.search(text):
        return "nstemi_suspected"
    if NEGATIVE_TESTS.search(text):
        return "nstemi_low_risk"
    return None
