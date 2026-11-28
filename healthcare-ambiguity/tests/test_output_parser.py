import json

from src.output_parser import parse_llm_output

INSTR = "Apply the cream regularly."


def raw(**kw):
    d = {"status": "NEEDS_CLARIFICATION", "label": "Underspecified", "is_ambiguous": False,
         "ambiguity_type": "Frequency", "ambiguous_phrase": "regularly",
         "explanation": "The word 'regularly' does not specify how often.",
         "clarification_needed": "Please clarify how often the cream should be applied.", "confidence": 0.85}
    d.update(kw)
    return json.dumps(d)


def test_valid_prediction_unchanged():
    p = parse_llm_output(raw(), INSTR)
    assert p["valid"] and not p["validation_applied"]
    assert p["normalized"] == p["validated"]


def test_invalid_json_and_empty():
    assert not parse_llm_output("not json", INSTR)["valid"]
    assert not parse_llm_output(None, INSTR)["valid"]


def test_missing_required_field():
    d = json.loads(raw()); del d["explanation"]
    p = parse_llm_output(json.dumps(d), INSTR)
    assert not p["valid"] and "Missing" in p["errors"][0]


def test_fenced_json_and_case_normalization():
    p = parse_llm_output("```json\n" + raw(label="underspecified", ambiguity_type="frequency") + "\n```", INSTR)
    assert p["valid"] and p["normalized"]["label"] == "Underspecified" and p["normalized"]["ambiguity_type"] == "Frequency"


def test_invalid_label_rejected():
    assert not parse_llm_output(raw(label="Maybe"), INSTR)["valid"]


def test_confidence_range():
    assert not parse_llm_output(raw(confidence=1.7 * 1000), INSTR)["valid"]
    assert not parse_llm_output(raw(confidence=-0.2), INSTR)["valid"]
    assert parse_llm_output(raw(confidence=85), INSTR)["normalized"]["confidence"] == 0.85


def test_clear_prediction_is_corrected_and_logged():
    p = parse_llm_output(raw(label="Clear", status="CLEAR"), INSTR)
    assert p["valid"] and p["validation_applied"]
    assert p["validated"]["ambiguity_type"] == "None" and p["validated"]["clarification_needed"] is None
    assert p["original_prediction"]["ambiguity_type"] == "Frequency"  # original untouched
    assert "Clear prediction" in p["validation_reason"]


def test_ambiguous_without_type_is_invalid():
    p = parse_llm_output(raw(label="Ambiguous", ambiguity_type="None"), INSTR)
    assert not p["valid"] and p["validated"] is None


def test_phrase_not_in_instruction_removed_not_silent():
    p = parse_llm_output(raw(ambiguous_phrase="twice weekly"), INSTR)
    assert p["valid"] and p["validated"]["ambiguous_phrase"] is None
    assert p["normalized"]["ambiguous_phrase"] == "twice weekly"
    assert "does not occur" in p["validation_reason"]


def test_inconsistent_explanation_and_invented_dose_replaced():
    p = parse_llm_output(raw(explanation="This is unclear.", clarification_needed="Apply 5 mg twice a day."), INSTR)
    assert "regularly" in p["validated"]["explanation"]
    assert "5 mg" not in p["validated"]["clarification_needed"]
    assert p["validation_applied"]


def test_is_ambiguous_status_derived_from_label():
    p = parse_llm_output(raw(is_ambiguous=True, status="CLEAR"), INSTR)
    assert p["normalized"]["is_ambiguous"] is False and p["normalized"]["status"] == "NEEDS_CLARIFICATION"
    assert p["normalization_notes"]
