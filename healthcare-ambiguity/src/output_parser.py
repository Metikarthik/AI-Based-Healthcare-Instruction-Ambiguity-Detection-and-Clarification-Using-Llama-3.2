"""Parse, normalize and consistency-validate the raw Llama output.

Three versions are always kept apart:
  1. raw        - the exact text returned by the model
  2. normalized - parsed + canonical spelling/types (the "raw Llama prediction" used for System 2)
  3. validated  - normalized + documented consistency corrections (input to the hybrid system)
Nothing is silently modified: every correction is listed in `validation_reason`.
"""
from __future__ import annotations

import json
import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, ValidationError

from .utils import (LABELS, TYPES, find_phrase, status_from_label, template_clarification,
                    template_explanation)


class LLMPrediction(BaseModel):
    status: Literal["CLEAR", "NEEDS_CLARIFICATION"]
    label: Literal["Ambiguous", "Underspecified", "Clear"]
    is_ambiguous: bool
    ambiguity_type: Literal["Temporal", "Frequency", "Quantity", "Reference", "None"]
    ambiguous_phrase: Optional[str] = None
    explanation: str = Field(min_length=1)
    clarification_needed: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0)  # self-reported, NOT a calibrated probability


REQUIRED = ("label", "ambiguity_type", "explanation", "confidence")
_UNIT = r"(?:mg|mcg|g|ml|units?|tablets?|capsules?|drops?|puffs?|times|hours?|days?)"


def _extract_json(raw: str) -> dict:
    text = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            raise
        return json.loads(m.group(0))


def _canon(value, allowed):
    if value is None:
        return None
    v = str(value).strip().lower()
    return next((a for a in allowed if a.lower() == v), str(value).strip())


def normalize(raw: str) -> tuple[dict | None, list[str], list[str]]:
    """Returns (normalized_dict | None, normalization_notes, errors)."""
    notes: list[str] = []
    try:
        data = _extract_json(raw)
        if not isinstance(data, dict):
            raise ValueError("JSON root is not an object")
    except (json.JSONDecodeError, ValueError) as exc:
        return None, notes, [f"Invalid JSON: {exc}"]
    data = {str(k).strip().lower(): v for k, v in data.items()}
    missing = [k for k in REQUIRED if k not in data or data[k] in (None, "")]
    if missing:
        return None, notes, [f"Missing required fields: {missing}"]
    data["label"] = _canon(data["label"], LABELS)
    data["ambiguity_type"] = "None" if data["ambiguity_type"] in (None, "", "null") else _canon(data["ambiguity_type"], TYPES)
    for key in ("ambiguous_phrase", "clarification_needed"):
        if isinstance(data.get(key), str) and data[key].strip().lower() in ("", "null", "none", "n/a"):
            data[key] = None
            notes.append(f"{key}: empty/placeholder string converted to null")
        data.setdefault(key, None)
    try:  # confidence like "85%" or 85
        c = float(str(data["confidence"]).strip().rstrip("%"))
        if 1 < c <= 100:
            notes.append(f"confidence {c} rescaled to {c / 100}")
            c /= 100
        data["confidence"] = c
    except ValueError:
        return None, notes, [f"confidence is not numeric: {data['confidence']!r}"]
    if data["label"] in LABELS:  # derivable fields
        want_status = status_from_label(data["label"])
        if data.get("status") != want_status:
            notes.append(f"status set to {want_status} from label (was {data.get('status')!r})")
            data["status"] = want_status
        if data.get("is_ambiguous") != (data["label"] == "Ambiguous"):
            notes.append(f"is_ambiguous set from label (was {data.get('is_ambiguous')!r})")
            data["is_ambiguous"] = data["label"] == "Ambiguous"
    try:
        return LLMPrediction(**{k: data.get(k) for k in LLMPrediction.model_fields}).model_dump(), notes, []
    except ValidationError as exc:
        return None, notes, [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()]


def validate_consistency(pred: dict, instruction: str) -> tuple[dict, list[str], list[str]]:
    """Returns (validated, corrections, blocking_errors). Does not mutate `pred`."""
    v, fixes, errors = dict(pred), [], []
    label, typ = v["label"], v["ambiguity_type"]
    if label == "Clear":
        for key, new in (("ambiguity_type", "None"), ("ambiguous_phrase", None), ("clarification_needed", None)):
            if v[key] != new:
                fixes.append(f"Clear prediction must have {key}={new!r} (was {v[key]!r})")
                v[key] = new
        return v, fixes, errors
    if typ == "None":
        errors.append("Non-clear prediction has no valid ambiguity_type")
        return v, fixes, errors
    phrase = v["ambiguous_phrase"]
    span = find_phrase(instruction, phrase)
    if phrase and not span:
        fixes.append(f"Phrase {phrase!r} does not occur in the instruction; phrase removed (unverified)")
        v["ambiguous_phrase"] = phrase = None
    elif span and instruction[span[0]:span[1]] != phrase:
        v["ambiguous_phrase"] = phrase = instruction[span[0]:span[1]]
        fixes.append("Phrase casing aligned to the instruction text")
    if phrase and phrase.lower() not in v["explanation"].lower():
        fixes.append("Explanation did not mention the flagged phrase; replaced by template explanation")
        v["explanation"] = template_explanation(typ, label, phrase)
    clar = v["clarification_needed"]
    if not clar or not clar.strip():
        fixes.append("Missing clarification request; template clarification used")
        v["clarification_needed"] = template_clarification(typ)
    else:
        invented = [m for m in re.findall(rf"\b\d+(?:\.\d+)?\s?{_UNIT}\b", clar, re.I)
                    if m.lower() not in instruction.lower()]
        if invented:
            fixes.append(f"Clarification contained details not in the instruction {invented}; template used")
            v["clarification_needed"] = template_clarification(typ)
    return v, fixes, errors


def parse_llm_output(raw_text: str | None, instruction: str) -> dict:
    """Full parsing pipeline. Always returns a dict; `valid` tells whether a usable prediction exists."""
    out = {"raw_text": raw_text, "normalized": None, "validated": None, "valid": False, "errors": [],
           "normalization_notes": [], "original_prediction": None, "corrected_prediction": None,
           "validation_applied": False, "validation_reason": ""}
    if not raw_text:
        out["errors"] = ["No model output"]
        return out
    norm, notes, errors = normalize(raw_text)
    out["normalization_notes"] = notes
    if norm is None:
        out["errors"] = errors
        return out
    out["normalized"] = out["original_prediction"] = norm
    validated, fixes, errors = validate_consistency(norm, instruction)
    out["errors"] = errors
    out["validation_applied"] = bool(fixes)
    out["validation_reason"] = "; ".join(fixes)
    if errors:
        return out
    out["validated"] = out["corrected_prediction"] = validated
    out["valid"] = True
    return out
