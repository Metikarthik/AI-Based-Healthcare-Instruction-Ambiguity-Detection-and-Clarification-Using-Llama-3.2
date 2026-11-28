"""System 2: standalone Llama 3.2 (3B) via the local Ollama API. The only LLM used in this project.

This module sends the original instruction and returns the RAW model text. It never sees baseline
predictions. Parsing/validation lives in output_parser.py.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import requests

from .utils import get_config


class OllamaError(Exception):
    """kind: not_running | model_missing | timeout | http_error | empty_response"""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


@dataclass
class LLMRun:
    ok: bool
    raw_text: str | None = None
    error: str | None = None
    error_kind: str | None = None
    latency_s: float | None = None


PROMPT_TEMPLATE = """You analyze the WORDING of written healthcare instructions. You are NOT giving medical advice.
Never invent doses, schedules, products, or clinical details.

Decide for the instruction below:
- "Clear": understandable in context (explicit time, frequency, amount, or a pronoun with exactly one possible referent).
- "Underspecified": important information is missing, but the sentence has one general meaning
  (e.g. 'regularly', 'later', 'a small amount', or a pronoun with no antecedent).
- "Ambiguous": the wording allows two or more reasonable interpretations
  (e.g. a pronoun that could refer to two products, a clock time without am/pm).

ambiguity_type must be one of: Temporal (when), Frequency (how often), Quantity (how much), Reference (pronouns), None.
Rules:
- A vague word alone is not proof of ambiguity. Do not classify by keywords alone; use the context.
- ambiguous_phrase must be copied EXACTLY from the instruction (null if Clear).
- Clear => ambiguity_type "None", ambiguous_phrase null, clarification_needed null.
- Otherwise clarification_needed is ONE short question/request asking an authorized healthcare professional or the
  author to clarify. Do not suggest any dose, amount, time or treatment.
- confidence is your own rough estimate between 0 and 1.
Return ONLY a JSON object with exactly these keys:
status ("CLEAR" or "NEEDS_CLARIFICATION"), label, is_ambiguous (true/false), ambiguity_type, ambiguous_phrase,
explanation, clarification_needed, confidence.

Examples:
Instruction: Use the balm on your lips before sleeping.
{{"status":"CLEAR","label":"Clear","is_ambiguous":false,"ambiguity_type":"None","ambiguous_phrase":null,"explanation":"The instruction gives a clear timing context.","clarification_needed":null,"confidence":0.9}}
Instruction: Put the balm on your lips every so often.
{{"status":"NEEDS_CLARIFICATION","label":"Underspecified","is_ambiguous":false,"ambiguity_type":"Frequency","ambiguous_phrase":"every so often","explanation":"The phrase 'every so often' does not specify how often the balm should be applied.","clarification_needed":"Please clarify how often the balm should be applied.","confidence":0.85}}
Instruction: Dab the balm and the serum on your lips. Wipe it off.
{{"status":"NEEDS_CLARIFICATION","label":"Ambiguous","is_ambiguous":true,"ambiguity_type":"Reference","ambiguous_phrase":"it","explanation":"The pronoun 'it' could refer to the balm or the serum.","clarification_needed":"Please clarify which product is being referred to.","confidence":0.85}}

Instruction: {instruction}
"""


def build_prompt(instruction: str) -> str:
    return PROMPT_TEMPLATE.format(instruction=instruction.strip())


def model_present(model: str, names: list[str]) -> bool:
    """'llama3.2' matches 'llama3.2' or 'llama3.2:latest'; a tagged name must match exactly."""
    if ":" in model:
        return model in names
    return any(n == model or n.startswith(model + ":") for n in names)


class LLMClient:
    def __init__(self, base_url: str | None = None, model: str | None = None, timeout: int | None = None):
        cfg = get_config()
        self.base_url = (base_url or cfg["base_url"]).rstrip("/")
        self.model = model or cfg["model"]
        self.timeout = timeout or cfg["timeout"]

    def check_availability(self) -> tuple[bool, str]:
        """Server reachable AND model already downloaded? (The app never pulls models itself.)"""
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=5)
            r.raise_for_status()
        except requests.exceptions.ConnectionError:
            return False, ("Ollama is not running or not installed. Install it from https://ollama.com, "
                           "start it, then run: ollama pull " + self.model)
        except requests.exceptions.Timeout:
            return False, "Ollama did not respond in time."
        except requests.exceptions.RequestException as exc:
            return False, f"Ollama returned an error: {exc}"
        names = [m.get("name", "") for m in r.json().get("models", [])]
        if not model_present(self.model, names):
            return False, f"Model '{self.model}' is not downloaded. Run: ollama pull {self.model}"
        return True, "ready"

    def generate(self, prompt: str) -> str:
        payload = {"model": self.model, "prompt": prompt, "stream": False, "format": "json",
                   "options": {"temperature": 0}}
        try:
            r = requests.post(f"{self.base_url}/api/generate", json=payload, timeout=self.timeout)
        except requests.exceptions.ConnectionError as exc:
            raise OllamaError("not_running", "Cannot connect to Ollama. Is it installed and running?") from exc
        except requests.exceptions.Timeout as exc:
            raise OllamaError("timeout", f"Ollama timed out after {self.timeout}s.") from exc
        if r.status_code == 404:
            raise OllamaError("model_missing", f"Model '{self.model}' not found. Run: ollama pull {self.model}")
        if r.status_code != 200:
            raise OllamaError("http_error", f"Ollama HTTP {r.status_code}: {r.text[:200]}")
        text = (r.json().get("response") or "").strip()
        if not text:
            raise OllamaError("empty_response", "Ollama returned an empty response.")
        return text


def run_llama(instruction: str, client: LLMClient | None = None) -> LLMRun:
    """Never raises: failures are returned as LLMRun(ok=False, ...)."""
    client = client or LLMClient()
    t0 = time.time()
    try:
        raw = client.generate(build_prompt(instruction))
        return LLMRun(True, raw_text=raw, latency_s=time.time() - t0)
    except OllamaError as exc:
        return LLMRun(False, error=str(exc), error_kind=exc.kind, latency_s=time.time() - t0)
    except Exception as exc:  # noqa: BLE001 - keep the app alive on any unexpected failure
        return LLMRun(False, error=f"Unexpected LLM failure: {exc}", error_kind="unexpected",
                      latency_s=time.time() - t0)
