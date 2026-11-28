"""System 3: hybrid NLP + Llama + validation.

The hybrid never blindly trusts either component. Decision rules (in order):
  H0  Llama unusable (unavailable / invalid JSON)      -> baseline result, flagged as baseline-only
  H1  same label and type                              -> accept; LLM text kept if it passed validation
  H2  same type, different label                       -> label chosen by the annotation rules
                                                          (vague word alone = Underspecified; structural
                                                          pattern / >=2 antecedents = Ambiguous)
  H3  different types                                  -> accept only if structural evidence (>=2 antecedents)
                                                          or a baseline finding supports the LLM's phrase and type
  H4  otherwise (incl. Clear vs. issue)                -> UNCERTAIN, human review requested (nothing forced)
All original predictions are preserved in the result.
"""
from __future__ import annotations

from .baseline_detector import BaselineResult, detect
from .llm_analyzer import LLMClient, run_llama
from .output_parser import parse_llm_output
from .preprocessing import SpacyModelMissingError
from .utils import (make_prediction, phrases_overlap, template_clarification, template_explanation)

REVIEW_CLARIFICATION = "Please have an authorized healthcare professional review this instruction."


def _issue_pred(label, typ, phrase, explanation=None, clarification=None, confidence=None):
    return make_prediction(label, typ, phrase, explanation or template_explanation(typ, label, phrase),
                           clarification or template_clarification(typ), confidence)


def combine(instruction: str, baseline: BaselineResult | None, parsed: dict | None) -> dict:
    """Fuse baseline evidence and the (validated) Llama prediction."""
    llm = parsed["validated"] if parsed and parsed.get("valid") else None
    base_pred = baseline.prediction if baseline else None
    result = {"rule": "", "agreement": "n/a", "contradictions": [], "needs_human_review": False,
              "evidence": [], "prediction": None}

    def done(rule, pred, agreement, review=False):
        result.update(rule=rule, prediction=pred, agreement=agreement, needs_human_review=review)
        return result

    if baseline is None and llm is None:
        return done("H0_NO_COMPONENT_AVAILABLE", make_prediction("Unavailable", explanation="No component produced a result."), "n/a", True)
    if llm is None:
        result["contradictions"].append("Llama result unavailable or invalid; baseline used alone")
        return done("H0_BASELINE_ONLY", dict(base_pred), "n/a")
    if baseline is None:
        return done("H0_LLM_ONLY", dict(llm), "n/a")

    bl, bt, ll, lt = baseline.label, baseline.ambiguity_type, llm["label"], llm["ambiguity_type"]
    result["evidence"] = [f"{f.type}/{f.label}: '{f.phrase}' ({f.evidence})" for f in baseline.findings]
    conf = llm["confidence"]  # self-reported by the LLM; not calibrated

    if (bl, bt) == (ll, lt):
        if ll == "Clear":
            return done("H1_AGREE_CLEAR", dict(llm), "full")
        phrase = llm["ambiguous_phrase"] or baseline.phrase
        expl = llm["explanation"] if llm["ambiguous_phrase"] else None
        return done("H1_AGREE_ISSUE", _issue_pred(ll, lt, phrase, expl, llm["clarification_needed"], conf), "full")

    if bl != "Clear" and ll != "Clear":
        if bt == lt:  # H2
            result["contradictions"].append(f"label disagreement: baseline={bl}, llama={ll} (type {bt})")
            phrase = llm["ambiguous_phrase"] if phrases_overlap(llm["ambiguous_phrase"], baseline.phrase) else baseline.phrase
            return done("H2_SAME_TYPE_ANNOTATION_RULES", _issue_pred(bl, bt, phrase, confidence=conf), "partial")
        result["contradictions"].append(f"type disagreement: baseline={bt}, llama={lt}")  # H3
        if bt == "Reference" and bl == "Ambiguous":
            return done("H3_STRUCTURAL_REFERENCE_EVIDENCE", _issue_pred(bl, bt, baseline.phrase, confidence=conf), "partial")
        support = next((f for f in baseline.findings if f.type == lt and phrases_overlap(f.phrase, llm["ambiguous_phrase"])), None)
        if support:
            return done("H3_LLM_SUPPORTED_BY_BASELINE", _issue_pred(support.label, lt, support.phrase, confidence=conf), "partial")

    # H4: unresolved disagreement (includes Clear vs issue)
    result["contradictions"].append(f"unresolved: baseline={bl}/{bt}, llama={ll}/{lt}")
    pred = make_prediction("Uncertain", "None", None,
                           f"The rule-based baseline ({bl}/{bt}) and Llama ({ll}/{lt}) disagree and the linguistic "
                           "evidence is insufficient to choose; no classification is forced.",
                           REVIEW_CLARIFICATION, None)
    pred["candidates"] = [{"source": "baseline", "label": bl, "type": bt, "phrase": baseline.phrase},
                          {"source": "llama", "label": ll, "type": lt, "phrase": llm["ambiguous_phrase"]}]
    return done("H4_UNCERTAIN_HUMAN_REVIEW", pred, "none", True)


def run_pipeline(instruction: str, client: LLMClient | None = None, use_llm: bool = True) -> dict:
    """Runs all three systems on one instruction. Component failures are captured, never raised."""
    out = {"instruction": instruction, "baseline": None, "baseline_error": None, "llm_run": None,
           "parsed": None, "hybrid": None}
    try:
        out["baseline"] = detect(instruction)
    except SpacyModelMissingError as exc:
        out["baseline_error"] = str(exc)
    except Exception as exc:  # noqa: BLE001
        out["baseline_error"] = f"Baseline failed: {exc}"
    if use_llm:
        out["llm_run"] = run_llama(instruction, client)
        out["parsed"] = parse_llm_output(out["llm_run"].raw_text if out["llm_run"].ok else None, instruction)
    out["hybrid"] = combine(instruction, out["baseline"], out["parsed"])
    return out
