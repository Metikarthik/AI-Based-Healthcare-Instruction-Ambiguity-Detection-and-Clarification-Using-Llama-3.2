import json

import requests

from src.baseline_detector import detect
from src.hybrid_analyzer import combine, run_pipeline
from src.llm_analyzer import LLMClient, OllamaError, build_prompt, model_present, run_llama
from src.output_parser import parse_llm_output


def llm_json(label, typ, phrase, instr_conf=0.8):
    clear = label == "Clear"
    return json.dumps({
        "status": "CLEAR" if clear else "NEEDS_CLARIFICATION", "label": label, "is_ambiguous": label == "Ambiguous",
        "ambiguity_type": typ, "ambiguous_phrase": phrase,
        "explanation": "Fine." if clear else f"The expression '{phrase}' is unclear.",
        "clarification_needed": None if clear else "Please clarify.", "confidence": instr_conf})


def hybrid(text, label, typ, phrase):
    return combine(text, detect(text), parse_llm_output(llm_json(label, typ, phrase), text))


def test_agreement_accepts():
    h = hybrid("Apply the cream regularly.", "Underspecified", "Frequency", "regularly")
    assert h["rule"] == "H1_AGREE_ISSUE" and h["prediction"]["label"] == "Underspecified" and not h["needs_human_review"]


def test_agree_clear():
    h = hybrid("Use the cream before bed.", "Clear", "None", None)
    assert h["rule"] == "H1_AGREE_CLEAR" and h["prediction"]["clarification_needed"] is None


def test_same_type_label_disagreement_uses_annotation_rules():
    h = hybrid("Apply the cream regularly.", "Ambiguous", "Frequency", "regularly")
    assert h["rule"].startswith("H2") and h["prediction"]["label"] == "Underspecified" and h["contradictions"]


def test_structural_reference_evidence_beats_wrong_llm_type():
    t = "Apply the cream and gel. Use it before bed."
    h = hybrid(t, "Underspecified", "Temporal", "before bed")
    assert h["rule"] == "H3_STRUCTURAL_REFERENCE_EVIDENCE" and h["prediction"]["ambiguity_type"] == "Reference"


def test_clear_vs_issue_is_uncertain_not_forced():
    for text, lab, typ, ph in [("Use the cream later.", "Clear", "None", None),
                               ("Use the cream before bed.", "Underspecified", "Temporal", "before bed")]:
        h = hybrid(text, lab, typ, ph)
        assert h["rule"] == "H4_UNCERTAIN_HUMAN_REVIEW" and h["needs_human_review"]
        assert h["prediction"]["label"] == "Uncertain" and len(h["prediction"]["candidates"]) == 2


def test_originals_preserved():
    t = "Apply the cream regularly."
    base = detect(t)
    parsed = parse_llm_output(llm_json("Clear", "Frequency", "regularly"), t)  # needs correction
    h = combine(t, base, parsed)
    assert parsed["original_prediction"]["ambiguity_type"] == "Frequency"
    assert parsed["corrected_prediction"]["ambiguity_type"] == "None"
    assert base.prediction["label"] == "Underspecified" and h["prediction"]["label"] == "Uncertain"


def test_llm_invalid_falls_back_to_baseline():
    t = "Apply the cream regularly."
    h = combine(t, detect(t), parse_llm_output("garbage", t))
    assert h["rule"] == "H0_BASELINE_ONLY" and h["prediction"]["label"] == "Underspecified"


# ---- Ollama handling (all mocked) ----
class Resp:
    def __init__(self, code=200, data=None, text=""):
        self.status_code, self._d, self.text = code, data or {}, text

    def json(self):
        return self._d

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(str(self.status_code))


def test_not_running(monkeypatch):
    def boom(*a, **k): raise requests.exceptions.ConnectionError()
    monkeypatch.setattr(requests, "get", boom); monkeypatch.setattr(requests, "post", boom)
    ok, msg = LLMClient().check_availability()
    assert not ok and "not running" in msg
    run = run_llama("x", LLMClient())
    assert not run.ok and run.error_kind == "not_running"


def test_model_missing(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *a, **k: Resp(data={"models": [{"name": "other:latest"}]}))
    ok, msg = LLMClient(model="llama3.2").check_availability()
    assert not ok and "ollama pull llama3.2" in msg
    monkeypatch.setattr(requests, "post", lambda *a, **k: Resp(404))
    assert run_llama("x", LLMClient()).error_kind == "model_missing"


def test_model_present_matching():
    assert model_present("llama3.2", ["llama3.2:latest"]) and not model_present("llama3.2", ["llama3.1:8b"])
    assert model_present("llama3.2:3b", ["llama3.2:3b"]) and not model_present("llama3.2:3b", ["llama3.2:latest"])


def test_timeout_and_empty_response(monkeypatch):
    def slow(*a, **k): raise requests.exceptions.Timeout()
    monkeypatch.setattr(requests, "post", slow)
    assert run_llama("x", LLMClient()).error_kind == "timeout"
    monkeypatch.setattr(requests, "post", lambda *a, **k: Resp(data={"response": " "}))
    assert run_llama("x", LLMClient()).error_kind == "empty_response"


def test_request_payload(monkeypatch):
    seen = {}
    def fake(url, json=None, timeout=None):
        seen.update(url=url, payload=json); return Resp(data={"response": "{}"})
    monkeypatch.setattr(requests, "post", fake)
    LLMClient(base_url="http://localhost:11434", model="llama3.2").generate("p")
    assert seen["url"].endswith("/api/generate")
    assert seen["payload"] == {"model": "llama3.2", "prompt": "p", "stream": False, "format": "json",
                               "options": {"temperature": 0}}


def test_prompt_does_not_contain_baseline_output():
    assert "Traditional" not in build_prompt("Use the cream later.") and "Use the cream later." in build_prompt("Use the cream later.")


class FakeClient:
    model = "llama3.2"
    def __init__(self, text=None, err=None): self.text, self.err = text, err
    def generate(self, prompt):
        if self.err: raise OllamaError("not_running", self.err)
        return self.text


def test_pipeline_survives_llm_failure():
    res = run_pipeline("Apply the cream regularly.", FakeClient(err="down"))
    assert res["baseline"].label == "Underspecified" and not res["llm_run"].ok
    assert res["hybrid"]["rule"] == "H0_BASELINE_ONLY"


def test_pipeline_full_with_mock():
    t = "Use the cream later."
    res = run_pipeline(t, FakeClient(text=llm_json("Underspecified", "Temporal", "later")))
    assert res["hybrid"]["prediction"]["label"] == "Underspecified" and res["hybrid"]["rule"] == "H1_AGREE_ISSUE"


def test_pipeline_without_llm_still_works():
    res = run_pipeline("Use the cream later.", use_llm=False)
    assert res["llm_run"] is None and res["baseline"].label == "Underspecified"
