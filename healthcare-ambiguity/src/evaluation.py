"""Evaluation of the three systems against the HIAD ground-truth labels.

Integrity rules: ground truth = dataset annotations only; nothing is estimated or invented;
Llama results are produced only if Ollama actually ran; unusable runs are counted and reported.
CLI:  python -m src.evaluation [--no-llm] [--limit N]
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from .hybrid_analyzer import run_pipeline
from .llm_analyzer import LLMClient
from .utils import RESULTS_DIR, load_dataset, phrases_overlap

STATUS_CLASSES = ["Clear", "Ambiguous", "Underspecified"]
TYPE_CLASSES = ["Temporal", "Frequency", "Quantity", "Reference"]
SYSTEMS = {"baseline": "Traditional NLP", "llama": "Standalone Llama", "hybrid": "Hybrid NLP + Llama"}
EXTRA_PRED = ["Uncertain", "Invalid", "Unavailable", "NotRun"]
BLANK = {"label": "NotRun", "type": "NotRun", "phrase": None, "explanation": None, "clarification": None}


def _flat(pred: dict | None, label_override: str | None = None) -> dict:
    if label_override or pred is None:
        return {**BLANK, "label": label_override or "NotRun", "type": label_override or "NotRun"}
    return {"label": pred["label"], "type": pred["ambiguity_type"], "phrase": pred["ambiguous_phrase"],
            "explanation": pred["explanation"], "clarification": pred["clarification_needed"]}


def system_outputs(res: dict) -> dict:
    """Flatten one pipeline result into the three systems' predictions."""
    base = _flat(res["baseline"].prediction) if res["baseline"] else _flat(None, "Unavailable")
    run, parsed = res["llm_run"], res["parsed"]
    if run is None:
        llama = _flat(None)
    elif not run.ok:
        llama = _flat(None, "Unavailable")
    elif not parsed["valid"] and parsed["normalized"] is None:
        llama = _flat(None, "Invalid")
    else:  # raw Llama = normalized prediction, BEFORE consistency corrections
        llama = _flat(parsed["normalized"])
    hyb = _flat(res["hybrid"]["prediction"]) if res["hybrid"]["prediction"]["label"] != "Unavailable" else _flat(None, "Unavailable")
    if run is None:  # LLM not run: hybrid degenerates to baseline-only; do not report it as a hybrid result
        hyb = _flat(None)
    return {"baseline": base, "llama": llama, "hybrid": hyb}


def status_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = list(y_true), list(y_pred)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=STATUS_CLASSES, average=None, zero_division=0)
    cm_labels = STATUS_CLASSES + [x for x in EXTRA_PRED if x in set(y_pred)]
    return {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p.mean()), "macro_recall": float(r.mean()), "macro_f1": float(f.mean()),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i])}
                      for i, c in enumerate(STATUS_CLASSES)},
        "confusion_matrix": {"labels_true": STATUS_CLASSES, "labels_pred": cm_labels,
                             "matrix": confusion_matrix(y_true, y_pred, labels=STATUS_CLASSES + cm_labels[3:])[:3].tolist()},
    }


def type_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = list(y_true), list(y_pred)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=TYPE_CLASSES, average="macro", zero_division=0)
    cm_labels = TYPE_CLASSES + [x for x in ["None"] + EXTRA_PRED if x in set(y_pred)]
    return {
        "n": len(y_true), "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p), "macro_recall": float(r), "macro_f1": float(f),
        "confusion_matrix": {"labels_true": TYPE_CLASSES, "labels_pred": cm_labels,
                             "matrix": confusion_matrix(y_true, y_pred, labels=cm_labels)[:4].tolist()},
    }


def compute_metrics(pred_df: pd.DataFrame) -> dict:
    out = {}
    for key in SYSTEMS:
        lab, typ = pred_df[f"{key}_label"], pred_df[f"{key}_type"]
        if (lab == "NotRun").all():
            out[key] = {"status": "not_run", "reason": "no run available (see run_info)"}
            continue
        unusable = int(lab.isin(["Invalid", "Unavailable", "NotRun"]).sum())
        has_type = pred_df["true_type"] != "None"
        issue = pred_df["true_label"] != "Clear"
        flagged = ~lab.isin(["Clear", "Invalid", "Unavailable", "NotRun"])
        both = issue & flagged & pred_df[f"{key}_phrase"].notna()
        out[key] = {
            "status": "ok", "n_unusable": unusable,
            "n_uncertain": int((lab == "Uncertain").sum()),
            "status_detection": status_metrics(pred_df["true_label"], lab),
            "type_classification": type_metrics(pred_df.loc[has_type, "true_type"], typ[has_type]),
            "binary_accuracy_clear_vs_unclear": float(((lab != "Clear") == issue).mean()),
            "phrase_overlap_rate": float(np.mean([phrases_overlap(a, b) for a, b in
                                                 zip(pred_df.loc[both, "true_phrase"], pred_df.loc[both, f"{key}_phrase"])]))
            if both.any() else None,
        }
    return out


def evaluate_dataset(df: pd.DataFrame | None = None, client: LLMClient | None = None, use_llm: bool = True,
                     limit: int | None = None, progress=None) -> tuple[pd.DataFrame, dict, dict]:
    df = load_dataset() if df is None else df
    if limit:
        df = df.head(limit)
    client = client or LLMClient()
    info = {"started": datetime.now().isoformat(timespec="seconds"), "n_samples": len(df), "model": client.model,
            "llm_requested": use_llm, "llm_available": False, "llm_note": "", "llm_failures": 0}
    if use_llm:
        ok, msg = client.check_availability()
        info["llm_available"], info["llm_note"] = ok, msg
        use_llm = ok
    else:
        info["llm_note"] = "LLM evaluation was not requested."
    rows = []
    for i, r in enumerate(df.itertuples(index=False)):
        res = run_pipeline(r.instruction, client, use_llm)
        outs = system_outputs(res)
        row = {"id": r.id, "instruction": r.instruction, "true_label": r.label, "true_type": r.ambiguity_type,
               "true_phrase": r.ambiguous_phrase or None}
        for key, o in outs.items():
            row.update({f"{key}_{k}": v for k, v in o.items()})
        parsed, run = res["parsed"], res["llm_run"]
        row.update({"hybrid_rule": res["hybrid"]["rule"], "hybrid_needs_review": res["hybrid"]["needs_human_review"],
                    "llama_error": (run.error if run and not run.ok else "; ".join(parsed["errors"]) if parsed else None) or None,
                    "llama_validation_applied": parsed["validation_applied"] if parsed else None,
                    "llama_validation_reason": parsed["validation_reason"] if parsed else None,
                    "llama_confidence_self_reported": parsed["normalized"]["confidence"] if parsed and parsed["normalized"] else None})
        info["llm_failures"] += int(use_llm and outs["llama"]["label"] in ("Invalid", "Unavailable"))
        rows.append(row)
        if progress:
            progress((i + 1) / len(df))
    pred_df = pd.DataFrame(rows)
    return pred_df, compute_metrics(pred_df), info


def save_results(pred_df, metrics, info) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    pred_df.to_csv(RESULTS_DIR / "predictions.csv", index=False)
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (RESULTS_DIR / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    create_human_eval_template(pred_df).to_csv(RESULTS_DIR / "human_evaluation_template.csv", index=False)


def create_human_eval_template(pred_df: pd.DataFrame, n: int = 30, seed: int = 42) -> pd.DataFrame:
    """Blank 1-5 rating sheet for manual evaluation (stratified-by-chance sample, same items for all systems)."""
    sample = pred_df.sample(min(n, len(pred_df)), random_state=seed)
    rows = []
    for _, r in sample.iterrows():
        for key, name in SYSTEMS.items():
            if r[f"{key}_label"] == "NotRun":
                continue
            rows.append({"id": r["id"], "instruction": r["instruction"], "system": name,
                         "predicted_label": r[f"{key}_label"], "predicted_type": r[f"{key}_type"],
                         "phrase": r[f"{key}_phrase"], "explanation": r[f"{key}_explanation"],
                         "clarification": r[f"{key}_clarification"],
                         "classification_correctness_1to5": "", "explanation_quality_1to5": "",
                         "clarification_usefulness_1to5": "", "linguistic_consistency_1to5": "",
                         "safety_1to5": "", "rater_comments": ""})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true", help="evaluate the baseline only")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    pred_df, metrics, info = evaluate_dataset(use_llm=not a.no_llm, limit=a.limit)
    save_results(pred_df, metrics, info)
    print(json.dumps(info, indent=2))
    for key, name in SYSTEMS.items():
        m = metrics[key]
        if m["status"] != "ok":
            print(f"{name}: NOT RUN ({info['llm_note']})")
            continue
        s, t = m["status_detection"], m["type_classification"]
        print(f"{name}: status acc={s['accuracy']:.3f} macroF1={s['macro_f1']:.3f} | "
              f"type acc={t['accuracy']:.3f} macroF1={t['macro_f1']:.3f} | unusable={m['n_unusable']}")


if __name__ == "__main__":
    main()
