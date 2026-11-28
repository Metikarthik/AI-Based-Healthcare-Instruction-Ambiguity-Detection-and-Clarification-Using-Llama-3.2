"""System 1: traditional NLP baseline (spaCy + rules + context analysis).

A lexicon hit is only a CANDIDATE. Each candidate is checked against its context (explicit time
anchors, explicit frequencies, quantity benign nouns, pronoun antecedents) before it counts.
Limits: pronoun resolution is a simple antecedent-counting heuristic over a small product lexicon.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .preprocessing import (AMBIGUITY_PATTERNS, NON_PRODUCT_REFERENTS, PLURAL_PRONOUNS, PRODUCT_NOUNS,
                            ProcessedText, find_candidate_spans, is_pronoun_token, preprocess)
from .utils import make_prediction, template_clarification, template_explanation

_NUM = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|twelve)"
EXPLICIT_CLOCK = re.compile(r"\b\d{1,2}(?::\d{2})?\s?(?:am|pm|a\.m\.|p\.m\.)|\bat \d{1,2}(?::\d{2})?\b", re.I)
EXPLICIT_DURATION = re.compile(rf"\b{_NUM}\s+(?:minutes?|hours?|days?|weeks?)\s*$", re.I)  # text before 'later'
EXPLICIT_FREQUENCY = re.compile(
    rf"\b(?:once|twice|thrice|daily|weekly|hourly|nightly|monthly)\b"
    rf"|\bevery (?:{_NUM}|other|second|third|morning|evening|night|day|week|hour)\b"
    rf"|\b{_NUM} times? (?:a|per|each|every) (?:day|week|hour|month|night)\b", re.I)
BENIGN_NOUNS = {"water", "food", "meal", "fluid", "juice", "milk", "rest", "time", "sleep", "sip"}
ARBITRARY_PRIORITY = {("Ambiguous", "Reference"): 0, ("Ambiguous", "Temporal"): 1, ("Ambiguous", "Frequency"): 2,
                      ("Ambiguous", "Quantity"): 3, ("Underspecified", "Temporal"): 4,
                      ("Underspecified", "Frequency"): 5, ("Underspecified", "Quantity"): 6,
                      ("Underspecified", "Reference"): 7}


@dataclass
class Finding:
    type: str
    label: str          # Ambiguous | Underspecified
    phrase: str
    start: int
    end: int
    evidence: str
    antecedents: list = field(default_factory=list)


@dataclass
class BaselineResult:
    label: str
    ambiguity_type: str
    phrase: str | None
    findings: list
    rejected: list      # candidates that were checked and discarded, with the reason
    prediction: dict

    def antecedent_count(self) -> int | None:
        for f in self.findings:
            if f.type == "Reference":
                return len(f.antecedents)
        return None


# ------------------------------------------------------------ 1. candidates
def detect_candidates(pt: ProcessedText) -> list[dict]:
    """Candidate phrase detection (lexicon only; no decision)."""
    return pt.relevant_phrases


# ------------------------------------------------------------ 2. context analysis
def _sentence_span(pt: ProcessedText, start: int) -> tuple[int, int]:
    for s in pt.doc.sents:
        if s.start_char <= start < s.end_char:
            return s.start_char, s.end_char
    return 0, len(pt.text)


def _next_noun_lemma(doc, end_char: int, limit: int = 3) -> str | None:
    toks = [t for t in doc if t.idx >= end_char][:limit]
    for t in toks:
        if t.pos_ == "NOUN":
            return t.lemma_.lower()
        if t.pos_ in ("VERB", "PUNCT"):
            break
    return None


def _product_antecedents(pt: ProcessedText, pron_tok) -> tuple[list, list]:
    """Product-noun referents (grouped when coordinated) and non-product referents before the pronoun,
    searched in the previous sentence and the current sentence."""
    doc = pt.doc
    sents = list(doc.sents)
    cur = next(i for i, s in enumerate(sents) if s.start <= pron_tok.i < s.end)
    lo = sents[max(cur - 1, 0)].start
    window = [t for t in doc[lo:pron_tok.i] if t.pos_ in ("NOUN", "PROPN")]
    prods = [t for t in window if t.lower_ in PRODUCT_NOUNS or t.lemma_.lower() in PRODUCT_NOUNS]
    others = [t for t in window if t.lower_ in NON_PRODUCT_REFERENTS]
    plural = lambda t: t.tag_ in ("NNS", "NNPS")  # noqa: E731
    wanted = PLURAL_PRONOUNS.__contains__(pron_tok.lower_)
    groups: list[list] = []
    for t in sorted(prods, key=lambda x: x.i):
        prev = groups[-1][-1] if groups else None
        between = doc[prev.i + 1:t.i] if prev is not None else []
        joined = prev is not None and (
            (t.dep_ == "conj" and t.head.i == prev.i)
            or (t.i - prev.i <= 4 and any(x.lower_ in {"and", ","} for x in between)
                and all(x.lower_ in {"and", ","} or x.pos_ in ("DET", "ADJ") for x in between)))
        if joined:
            groups[-1].append(t)
        else:
            groups.append([t])
    if wanted:  # plural pronoun: plural noun or coordinated group
        refs = [g for g in groups if len(g) > 1 or plural(g[0])]
    else:       # singular pronoun: each singular noun is a separate possible referent
        refs = [[t] for g in groups for t in g if not plural(t)]
    return [" + ".join(x.text for x in g) for g in refs], [t.text for t in others]


def analyze_context(pt: ProcessedText, cand: dict) -> tuple[Finding | None, str]:
    """Decide whether a candidate is a real issue. Returns (Finding|None, reason)."""
    typ, start, end, text = cand["type"], cand["start"], cand["end"], cand["text"]
    s0, s1 = _sentence_span(pt, start)
    sent = pt.text[s0:s1]
    outside = lambda rx: next((m for m in rx.finditer(pt.text, s0, s1) if m.end() <= start or m.start() >= end), None)  # noqa: E731

    if typ == "Temporal":
        if "later" in text.lower() and EXPLICIT_DURATION.search(pt.text[s0:start]):
            return None, "'later' is anchored by an explicit duration"
        if outside(EXPLICIT_CLOCK):
            return None, "explicit clock time in the same sentence"
        return Finding(typ, "Underspecified", text, start, end, "vague timing word, no explicit time anchor"), ""
    if typ == "Frequency":
        if outside(EXPLICIT_FREQUENCY):
            return None, "explicit frequency expression in the same sentence"
        return Finding(typ, "Underspecified", text, start, end, "vague frequency word, no explicit frequency"), ""
    if typ == "Quantity":
        low = text.lower()
        if low == "enough" and re.match(r"\s+\w+\s+(?:to|for)\b|\s+(?:to|for)\b", pt.text[end:end + 25], re.I):
            return None, "'enough' has a functional criterion ('to'/'for' clause)"
        noun = _next_noun_lemma(pt.doc, end)
        if low != "enough" and noun in BENIGN_NOUNS:
            return None, f"quantifier modifies a non-medication noun ('{noun}')"
        return Finding(typ, "Underspecified", text, start, end, "vague quantity word, no explicit amount"), ""
    # Reference
    tok = pt.doc.char_span(start, end, alignment_mode="expand")
    if tok is None or not is_pronoun_token(tok[0]):
        return None, "not a pronoun use (determiner, relative or expletive)"
    antecedents, others = _product_antecedents(pt, tok[0])
    if len(antecedents) >= 2:
        return Finding(typ, "Ambiguous", text, start, end,
                       f"{len(antecedents)} compatible product antecedents: {antecedents}", antecedents), ""
    if len(antecedents) == 1:
        return None, f"single product antecedent: {antecedents[0]}"
    if others:
        return None, f"antecedent is a non-product noun ({others}); not flagged"
    return Finding(typ, "Underspecified", text, start, end, "pronoun without any antecedent in context"), ""


def pattern_findings(text: str) -> list[Finding]:
    """Genuine-ambiguity patterns (multiple readings), independent of the vague-word lexicon."""
    out = []
    for typ, pats in AMBIGUITY_PATTERNS.items():
        for rx, why in pats:
            for m in re.finditer(rx, text, flags=re.IGNORECASE):
                out.append(Finding(typ, "Ambiguous", m.group(0), m.start(), m.end(), why))
    return out


# ------------------------------------------------------------ 3. classification
def classify(findings: list[Finding]) -> Finding | None:
    """Pick the primary finding: true ambiguity first, then by fixed type priority."""
    return min(findings, key=lambda f: (ARBITRARY_PRIORITY[(f.label, f.type)], f.start), default=None)


# ------------------------------------------------------------ 4. final decision
def detect(text: str) -> BaselineResult:
    pt = preprocess(text)
    findings, rejected = [], []
    for cand in detect_candidates(pt):
        f, reason = analyze_context(pt, cand)
        if f:
            findings.append(f)
        else:
            rejected.append({"phrase": cand["text"], "type": cand["type"], "reason": reason})
    pats = pattern_findings(text)
    # a pattern match supersedes overlapping vague-word findings
    findings = [f for f in findings if not any(f.start < p.end and p.start < f.end for p in pats)] + pats
    primary = classify(findings)
    if primary is None:
        pred = make_prediction("Clear", "None", None,
                               template_explanation("None", "Clear", None), None, None)
        return BaselineResult("Clear", "None", None, [], rejected, pred)
    pred = make_prediction(primary.label, primary.type, primary.phrase,
                           template_explanation(primary.type, primary.label, primary.phrase),
                           template_clarification(primary.type), None)
    return BaselineResult(primary.label, primary.type, primary.phrase, findings, rejected, pred)
