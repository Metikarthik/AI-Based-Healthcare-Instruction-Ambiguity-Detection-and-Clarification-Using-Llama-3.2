"""Shared constants, configuration, text templates and dataset validation."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "data" / "healthcare_ambiguity_dataset.csv"
RESULTS_DIR = ROOT / "results"
load_dotenv(ROOT / ".env")

LABELS = ("Ambiguous", "Underspecified", "Clear")
TYPES = ("Temporal", "Frequency", "Quantity", "Reference", "None")
PHENOMENA = ("True Ambiguity", "Underspecification", "Clear")
LABEL_TO_PHENOMENON = dict(zip(LABELS, PHENOMENA))
DATASET_COLUMNS = ["id", "instruction", "label", "ambiguity_type", "phenomenon", "ambiguous_phrase",
                   "ambiguity_explanation", "expected_clarification", "annotation_notes"]

CLEAR_EXPLANATION = "The instruction is specified well enough for its context; no unclear phrase was identified."


def get_config() -> dict:
    """Ollama settings from .env (no API keys needed)."""
    return {
        "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
        "model": os.getenv("OLLAMA_MODEL", "llama3.2"),
        "timeout": int(os.getenv("OLLAMA_TIMEOUT", "120")),
    }


# ---------------------------------------------------------------- templates
def template_explanation(amb_type: str, label: str, phrase: str | None) -> str:
    p = phrase or "the expression"
    if label == "Clear":
        return CLEAR_EXPLANATION
    if amb_type == "Reference":
        if label == "Ambiguous":
            return f"The pronoun '{p}' could refer to more than one product."
        return f"The pronoun '{p}' has no clear antecedent in the instruction."
    if label == "Ambiguous":
        return f"The expression '{p}' allows more than one reasonable interpretation."
    return {
        "Temporal": f"The expression '{p}' does not specify when the action should happen.",
        "Frequency": f"The expression '{p}' indicates recurrence but does not specify how often the action should happen.",
        "Quantity": f"The expression '{p}' does not specify the intended quantity.",
    }.get(amb_type, f"The expression '{p}' is unclear.")


def template_clarification(amb_type: str) -> str:
    return {
        "Temporal": "Please clarify the intended timing with the healthcare professional.",
        "Frequency": "Please clarify how often this should be done with the healthcare professional.",
        "Quantity": "Please clarify the required amount with the healthcare professional.",
        "Reference": "Please clarify which product is being referred to.",
    }.get(amb_type, "Please clarify this instruction with the healthcare professional.")


def status_from_label(label: str) -> str:
    return "CLEAR" if label == "Clear" else "NEEDS_CLARIFICATION"


def make_prediction(label, amb_type="None", phrase=None, explanation="", clarification=None, confidence=None) -> dict:
    """Unified prediction dict shared by all three systems."""
    return {
        "status": status_from_label(label) if label in LABELS else "NEEDS_HUMAN_REVIEW",
        "label": label,
        "is_ambiguous": label == "Ambiguous",
        "ambiguity_type": amb_type,
        "ambiguous_phrase": phrase,
        "explanation": explanation,
        "clarification_needed": clarification,
        "confidence": confidence,
    }


def find_phrase(text: str, phrase: str | None) -> tuple[int, int] | None:
    """Case-insensitive, whitespace-tolerant search. Returns (start, end) or None."""
    if not phrase or not phrase.strip():
        return None
    pattern = r"\s+".join(re.escape(w) for w in phrase.strip().split())
    m = re.search(pattern, text, flags=re.IGNORECASE)
    return (m.start(), m.end()) if m else None


def phrases_overlap(a: str | None, b: str | None) -> bool:
    a, b = (a or "").lower().strip(), (b or "").lower().strip()
    return bool(a and b and (a in b or b in a))


# ----------------------------------------------------------------- dataset
def load_dataset(path: Path | str = DATASET_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Run `python data/build_dataset.py`.")
    return pd.read_csv(path, keep_default_na=False, dtype=str)


def validate_dataset(df: pd.DataFrame) -> dict:
    """Automatic consistency checks. Returns {'errors', 'warnings', 'stats'}."""
    errors, warnings = [], []
    missing = [c for c in DATASET_COLUMNS if c not in df.columns]
    if missing:
        return {"errors": [f"Missing columns: {missing}"], "warnings": [], "stats": {}}
    if len(df) < 200:
        errors.append(f"Only {len(df)} rows; at least 200 required.")
    if df["id"].duplicated().any():
        errors.append("Duplicate ids found.")
    norm = df["instruction"].str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    dups = df[norm.duplicated(keep=False)]["id"].tolist()
    if dups:
        errors.append(f"Duplicate instructions: {dups}")
    for _, r in df.iterrows():
        rid = r["id"]
        if r["label"] not in LABELS:
            errors.append(f"{rid}: invalid label '{r['label']}'")
        if r["ambiguity_type"] not in TYPES:
            errors.append(f"{rid}: invalid ambiguity_type '{r['ambiguity_type']}'")
        if r["phenomenon"] not in PHENOMENA:
            errors.append(f"{rid}: invalid phenomenon '{r['phenomenon']}'")
        if LABEL_TO_PHENOMENON.get(r["label"]) != r["phenomenon"]:
            errors.append(f"{rid}: label '{r['label']}' inconsistent with phenomenon '{r['phenomenon']}'")
        if r["label"] == "Clear":
            if r["ambiguity_type"] != "None":
                errors.append(f"{rid}: Clear item must have ambiguity_type None")
            if r["ambiguous_phrase"] or r["expected_clarification"]:
                errors.append(f"{rid}: Clear item must not have a phrase or clarification")
        else:
            if r["ambiguity_type"] == "None":
                errors.append(f"{rid}: non-clear item needs an ambiguity_type")
            if not find_phrase(r["instruction"], r["ambiguous_phrase"]):
                errors.append(f"{rid}: phrase '{r['ambiguous_phrase']}' not found in instruction")
            if not r["ambiguity_explanation"].strip() or not r["expected_clarification"].strip():
                errors.append(f"{rid}: missing explanation or clarification")
            if r["ambiguous_phrase"] and r["ambiguous_phrase"].lower() not in r["ambiguity_explanation"].lower():
                warnings.append(f"{rid}: explanation does not mention the phrase")
        if re.search(r"\b\d+\s?(mg|mcg|ml)\b", r["expected_clarification"], re.I):
            errors.append(f"{rid}: clarification contains a dosage-like value")
    stats = {
        "n_rows": len(df),
        "by_label": df["label"].value_counts().to_dict(),
        "by_type": df["ambiguity_type"].value_counts().to_dict(),
        "by_type_and_label": df.groupby(["ambiguity_type", "label"]).size().rename("n").reset_index().to_dict("records"),
    }
    return {"errors": errors, "warnings": warnings, "stats": stats}


def write_validation_report(report: dict, path: Path | None = None) -> Path:
    path = path or RESULTS_DIR / "dataset_validation_report.md"
    s = report["stats"]
    lines = ["# HIAD automatic validation report", "",
             f"- Rows: {s.get('n_rows')}", f"- Errors: {len(report['errors'])}", f"- Warnings: {len(report['warnings'])}", "",
             "## Distribution", "", "| ambiguity_type | label | n |", "|---|---|---:|"]
    lines += [f"| {r['ambiguity_type']} | {r['label']} | {r['n']} |" for r in s.get("by_type_and_label", [])]
    lines += ["", "## Errors", ""] + ([f"- {e}" for e in report["errors"]] or ["None"])
    lines += ["", "## Warnings", ""] + ([f"- {w}" for w in report["warnings"]] or ["None"])
    lines += ["", "> Automatic checks verify internal consistency only. They do NOT replace manual review",
              "> of the annotations (see data/dataset_documentation.md)."]
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


if __name__ == "__main__":  # python -m src.utils  -> validate dataset and write report
    rep = validate_dataset(load_dataset())
    print(write_validation_report(rep))
    print(f"errors={len(rep['errors'])} warnings={len(rep['warnings'])}")
    sys.exit(1 if rep["errors"] else 0)
