"""spaCy preprocessing. The pipeline is loaded once (cached).

spaCy provides tokens, sentences, POS tags, dependencies, entities and noun chunks. It does NOT
resolve coreference or meaning; later stages use these features only as linguistic evidence.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

SPACY_MODEL = "en_core_web_sm"

_NUM = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|twelve)"
_DAY = r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"

# Candidate lexicon (regex). A match is only a CANDIDATE; baseline_detector decides from context.
CANDIDATE_PATTERNS: dict[str, list[str]] = {
    "Temporal": [
        r"\bsometime\b(?: (?:later|today|tonight|tomorrow|this \w+|in the \w+))?",
        r"\bat some (?:point|time|stage)(?: (?:today|tonight|tomorrow|this \w+))?",
        r"\b(?:a (?:bit|little|while) )?later(?: on| today| tonight| tomorrow| this (?:morning|afternoon|evening))?",
        r"\bsoon(?: after)?\b", r"\bas soon as (?:possible|you can)\b",
        r"\bafter that\b", r"\bafterwards\b", r"\bshortly\b", r"\bin a while\b", r"\bafter a while\b",
        r"\bin due course\b", r"\beventually\b", r"\bwhen you get a chance\b",
        r"\bwhen (?:you are |you're )?ready\b", r"\bat your convenience\b",
    ],
    "Frequency": [
        r"\bregularly\b", r"\bfrequently\b", r"\boccasionally\b", r"\bperiodically\b", r"\boften\b",
        r"\bsometimes\b", r"\bfrom time to time\b", r"\bevery now and then\b", r"\bnow and (?:then|again)\b",
        r"\bonce in a while\b", r"\bevery so often\b", r"\bas (?:needed|required)\b",
        r"\bwhen (?:needed|necessary|required)\b", r"\bas often as (?:possible|you can|needed)\b",
        r"\b(?:several|multiple|many|a few) times (?:a|per) (?:day|week|month)\b", r"\bmost days\b",
        r"\bon and off\b",
    ],
    "Quantity": [
        r"\b(?:an?|the) (?:small|large|big|tiny|moderate|generous|liberal|good|decent|sufficient|adequate|"
        r"suitable|appropriate|reasonable|right|usual|correct) (?:amount|quantity)\b",
        r"\ba (?:dab|squirt|dollop|splash|handful) of\b", r"\bplenty of\b", r"\blots? of\b", r"\ba lot of\b",
        r"\ba couple of\b", r"\ba few\b(?! times)", r"\ba (?:little|bit)(?: of)?\b(?! later| while)",
        r"\bseveral\b(?! times)", r"\bsome\b", r"\benough\b",
    ],
    "Reference": [r"\b(?:it|this|that|they|them|these|those)\b"],
}

# Patterns that signal genuine (multi-reading) ambiguity, independent of vague words.
AMBIGUITY_PATTERNS: dict[str, list[tuple[str, str]]] = {
    "Temporal": [
        (rf"\bat \d{{1,2}}(?::\d{{2}})? (?:tomorrow|today|on {_DAY})\b(?! ?(?:morning|evening|night|afternoon))",
         "clock time without am/pm or part of day"),
        (r"\bthe end of (?:the |this |next )*week\b", "'end of week' can mean Friday or Sunday"),
        (r"\bthe week after next\b", "'week after next' has two common readings"),
        (rf"\bby {_DAY}\b", "'by <day>' can be inclusive or exclusive"),
    ],
    "Frequency": [(r"\bbi-?(?:weekly|monthly)\b", "'bi-' prefix means both 'twice per' and 'every two'")],
    "Quantity": [
        (rf"\b{_NUM}\s+(?:\w+\s+)?(?:drops?|puffs?|sprays?|patch(?:es)?|grams?|units?)(?:\s+of\s+\w+)?\s+"
         r"(?:in|on|to|into)\s+(?:your|the|both)\s+(?:\w+\s+)?(?:eyes|ears|hands|arms|legs|feet|knees|nostrils|elbows)"
         r"(?:\s+and\s+\w+)?\b", "amount given for several body parts without 'each'"),
    ],
}

PRONOUNS = {"it", "this", "that", "they", "them", "these", "those"}
PLURAL_PRONOUNS = {"they", "them", "these", "those"}
PRODUCT_NOUNS = {"cream", "gel", "ointment", "lotion", "medicine", "medication", "tablet", "pill", "capsule",
                 "inhaler", "drop", "drops", "spray", "patch", "syrup", "powder", "bandage", "dressing", "balm",
                 "supplement", "vitamin", "mouthwash", "antacid", "creams", "lotions", "tablets", "capsules",
                 "pills", "ointments", "gels", "sprays", "patches"}
NON_PRODUCT_REFERENTS = {"hand", "hands", "foot", "feet", "arm", "arms", "leg", "legs", "face", "eye", "eyes",
                         "ear", "ears", "skin", "knee", "knees", "rash", "wound", "area", "nose", "nostril"}


class SpacyModelMissingError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def get_nlp():
    import spacy
    try:
        return spacy.load(SPACY_MODEL)
    except OSError as exc:
        raise SpacyModelMissingError(
            f"spaCy model '{SPACY_MODEL}' is not installed. Run: python -m spacy download {SPACY_MODEL}") from exc


@dataclass
class ProcessedText:
    text: str
    doc: object
    tokens: list[str]
    sentences: list[str]
    pos_tags: list[tuple[str, str]]
    dependencies: list[tuple[str, str, str]]
    pronouns: list[dict] = field(default_factory=list)
    noun_phrases: list[dict] = field(default_factory=list)
    temporal_expressions: list[str] = field(default_factory=list)
    relevant_phrases: list[dict] = field(default_factory=list)


def find_candidate_spans(text: str) -> list[dict]:
    """All lexicon matches, overlaps resolved by keeping the longest span."""
    found = []
    for amb_type, patterns in CANDIDATE_PATTERNS.items():
        for pat in patterns:
            for m in re.finditer(pat, text, flags=re.IGNORECASE):
                found.append({"type": amb_type, "text": m.group(0), "start": m.start(), "end": m.end()})
    found.sort(key=lambda c: (-(c["end"] - c["start"]), c["start"]))
    kept = []
    for c in found:
        if not any(c["start"] < k["end"] and k["start"] < c["end"] for k in kept):
            kept.append(c)
    return sorted(kept, key=lambda c: c["start"])


def is_pronoun_token(tok) -> bool:
    """True pronoun use only (not determiners, relative 'that', or expletive 'it')."""
    return (tok.lower_ in PRONOUNS and tok.pos_ == "PRON" and tok.dep_ not in ("expl", "det")
            and tok.tag_ != "WDT")


def preprocess(text: str) -> ProcessedText:
    doc = get_nlp()(text)
    sents = list(doc.sents)
    sent_of = {t.i: si for si, s in enumerate(sents) for t in s}
    pronouns = [{"text": t.text, "index": t.i, "sentence": sent_of[t.i], "dep": t.dep_, "tag": t.tag_}
                for t in doc if is_pronoun_token(t)]
    nps = [{"text": c.text, "head": c.root.lemma_.lower(), "plural": c.root.tag_ in ("NNS", "NNPS"),
            "sentence": sent_of[c.root.i]} for c in doc.noun_chunks]
    temporal = [e.text for e in doc.ents if e.label_ in ("DATE", "TIME")]
    temporal += re.findall(r"\b\d{1,2}(?::\d{2})?\s?(?:am|pm|a\.m\.|p\.m\.)", text, flags=re.IGNORECASE)
    return ProcessedText(
        text=text, doc=doc, tokens=[t.text for t in doc], sentences=[s.text for s in sents],
        pos_tags=[(t.text, t.pos_) for t in doc], dependencies=[(t.text, t.dep_, t.head.text) for t in doc],
        pronouns=pronouns, noun_phrases=nps, temporal_expressions=temporal,
        relevant_phrases=find_candidate_spans(text))
