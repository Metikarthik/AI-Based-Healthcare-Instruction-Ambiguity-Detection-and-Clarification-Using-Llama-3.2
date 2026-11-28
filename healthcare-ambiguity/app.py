"""Streamlit dashboard:  streamlit run app.py"""
from __future__ import annotations

import html
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.evaluation import SYSTEMS, evaluate_dataset, save_results
from src.hybrid_analyzer import run_pipeline
from src.llm_analyzer import LLMClient
from src.preprocessing import SpacyModelMissingError, get_nlp
from src.utils import RESULTS_DIR, find_phrase, load_dataset, validate_dataset

TITLE = "AI-Based Healthcare Instruction Ambiguity Detection and Clarification Using Llama 3.2"
SUBTITLE = "A Comparative Study of Traditional NLP and Hybrid NLP Approaches"
DISCLAIMER = ("Academic NLP research prototype. It analyzes the *wording* of instructions only. It is NOT a medical "
              "diagnosis, prescription or treatment tool and never suggests doses or schedules. When something is "
              "unclear, ask an authorized healthcare professional.")
EXAMPLES = ["Use the cream before bed.", "Apply the cream twice daily.", "Apply the cream regularly.",
            "Use the cream later.", "Apply a small amount.", "Apply the cream and gel. Use it before bed."]

st.set_page_config(page_title="Healthcare Ambiguity Detection", page_icon="🩺", layout="wide")
st.markdown("""<style>
html, body, [class*="css"] {font-family: Georgia, 'Times New Roman', serif;}
h1, h2, h3 {font-family: Georgia, serif; color:#1f3a5f;}
.card {border:1px solid #d5dbe5; border-radius:8px; padding:14px 16px; background:#fafbfd; height:100%;}
.card h4 {margin:0 0 6px 0; color:#1f3a5f;}
.badge {display:inline-block; padding:2px 10px; border-radius:12px; font-size:0.85em; color:#fff;}
mark {background:#ffe08a; padding:0 2px; border-radius:3px;}
</style>""", unsafe_allow_html=True)

COLORS = {"Clear": "#2e7d32", "Ambiguous": "#c62828", "Underspecified": "#ef6c00", "Uncertain": "#6a1b9a"}


@st.cache_resource
def _warm_spacy():
    try:
        get_nlp()
        return None
    except SpacyModelMissingError as exc:
        return str(exc)


@st.cache_data
def _dataset():
    return load_dataset()


def highlight(text: str, phrase: str | None) -> str:
    span = find_phrase(text, phrase)
    if not span:
        return html.escape(text)
    return html.escape(text[:span[0]]) + "<mark>" + html.escape(text[span[0]:span[1]]) + "</mark>" + html.escape(text[span[1]:])


def result_card(title: str, pred: dict | None, text: str, note: str = "", show_conf: bool = False):
    if pred is None:
        st.markdown(f"<div class='card'><h4>{title}</h4><i>{html.escape(note or 'No result.')}</i></div>", unsafe_allow_html=True)
        return
    label = pred["label"]
    status = pred["status"].replace("_", " ")
    body = (f"<span class='badge' style='background:{COLORS.get(label, '#555')}'>{label}</span> "
            f"<b>{status}</b><br>"
            f"<b>Type:</b> {pred['ambiguity_type']}<br>"
            f"<b>Phrase:</b> {('<mark>' + html.escape(pred['ambiguous_phrase']) + '</mark>') if pred['ambiguous_phrase'] else '—'}<br>"            f"<b>Explanation:</b> {html.escape(pred['explanation'] or '')}<br>"
            f"<b>Clarification:</b> {html.escape(pred['clarification_needed'] or '—')}")
    if show_conf and pred.get("confidence") is not None:
        body += f"<br><b>Confidence (self-reported):</b> {pred['confidence']:.2f}"
    if note:
        body += f"<br><small><i>{html.escape(note)}</i></small>"
    st.markdown(f"<div class='card'><h4>{title}</h4>{body}</div>", unsafe_allow_html=True)


def analyze(text: str):
    client = LLMClient()
    ok, msg = client.check_availability()
    res = run_pipeline(text, client, use_llm=ok)
    st.session_state["last"] = {"text": text, "res": res, "llm_ok": ok, "llm_msg": msg}


def render_three(last: dict):
    res, text = last["res"], last["text"]
    if not last["llm_ok"]:
        st.warning(f"Llama unavailable: {last['llm_msg']}  \nThe traditional NLP baseline still works.")
    if res["baseline_error"]:
        st.error(res["baseline_error"])
    run, parsed, hyb = res["llm_run"], res["parsed"], res["hybrid"]
    c1, c2, c3 = st.columns(3)
    with c1:
        result_card("1 · Traditional NLP", res["baseline"].prediction if res["baseline"] else None, text, res["baseline_error"] or "")
    with c2:
        if run is None:
            result_card("2 · Standalone Llama", None, text, "Not run (Ollama unavailable).")
        elif not run.ok:
            result_card("2 · Standalone Llama", None, text, run.error)
        elif parsed["normalized"] is None:
            result_card("2 · Standalone Llama", None, text, "Invalid model output: " + "; ".join(parsed["errors"]))
        else:
            result_card("2 · Standalone Llama", {**parsed["normalized"]}, text, "Raw (normalized) prediction", True)
    with c3:
        hp = hyb["prediction"]
        note = f"Rule {hyb['rule']}" + (" — human review requested" if hyb["needs_human_review"] else "")
        result_card("3 · Hybrid", hp, text, note, show_conf=hyb["rule"].startswith(("H1", "H2", "H3")))
    with st.expander("Details: preserved predictions, evidence and validation"):
        if parsed and parsed["raw_text"]:
            st.markdown("**Raw Llama text**"); st.code(parsed["raw_text"], language="json")
            st.markdown("**Normalized prediction**"); st.json(parsed["normalized"])
            st.markdown("**Validated prediction** (what the hybrid receives)"); st.json(parsed["validated"])
            st.write("validation_applied:", parsed["validation_applied"], "| validation_reason:", parsed["validation_reason"] or "—")
        if hyb["contradictions"]:
            st.markdown("**Contradictions:** " + "; ".join(hyb["contradictions"]))
        if res["baseline"]:
            st.markdown("**Baseline evidence:** " + ("; ".join(hyb["evidence"]) or "no issue found"))
            if res["baseline"].rejected:
                st.markdown("**Candidates checked and rejected:**")
                st.table(pd.DataFrame(res["baseline"].rejected))
        st.caption("LLM confidence is self-reported and is not a calibrated probability. The baseline gives no confidence.")


def confusion_fig(cm: dict, title: str):
    mat = np.array(cm["matrix"])
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    ax.imshow(mat, cmap="Blues")
    ax.set_xticks(range(len(cm["labels_pred"])), cm["labels_pred"], rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(cm["labels_true"])), cm["labels_true"], fontsize=8)
    for (i, j), v in np.ndenumerate(mat):
        ax.text(j, i, int(v), ha="center", va="center", fontsize=9, color="white" if v > mat.max() / 2 else "black")
    ax.set_xlabel("Predicted", fontsize=8); ax.set_ylabel("True", fontsize=8); ax.set_title(title, fontsize=9)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ pages
def page_home():
    st.title(TITLE); st.caption(SUBTITLE)
    st.info(DISCLAIMER)
    st.header("Introduction")
    st.write("Written healthcare instructions such as “apply the cream regularly” can be understood in different ways. "
             "This project detects such wording, classifies it, explains why it is unclear and drafts a safe clarification request.")
    st.header("Problem statement")
    st.write("Healthcare instructions may contain ambiguous expressions, vague frequencies, unclear timing, unspecified "
             "quantities and uncertain references. The system must find the responsible phrase, classify the issue, "
             "explain it and ask for clarification, without inventing any medical detail.")
    st.header("Objectives")
    st.markdown("1. Detect ambiguity and unclear expressions in healthcare instructions.\n"
                "2. Build a manually curated, annotated synthetic dataset (HIAD).\n"
                "3. Integrate Llama 3.2 with traditional NLP.\n"
                "4. Identify four categories (Temporal, Frequency, Quantity, Reference) and explain them.\n"
                "5. Generate safe clarification requests.\n"
                "6. Compare traditional NLP, standalone Llama and the hybrid system with real metrics.")
    st.header("Application domain")
    st.write("Healthcare communication: written medical and healthcare instructions. "
             "**Ambiguous** = two or more reasonable readings; **Underspecified** = information missing but one general meaning; "
             "**Clear** = sufficiently understandable.")
    st.header("Architecture")
    st.code("Instruction ─► spaCy preprocessing ─► Rule-based baseline (System 1) ─┐\n"
            "     │                                                                ├─► Hybrid decision engine ─► result\n"
            "     └────────► Llama 3.2 via Ollama ─► JSON parser/validator ───────┘   (System 3)\n"
            "                 (System 2 = normalized Llama output)", language="text")


def page_analyzer():
    st.title("Instruction Analyzer")
    st.caption(DISCLAIMER)
    err = _warm_spacy()
    if err:
        st.error(err)
    ex = st.selectbox("Try an example (optional)", [""] + EXAMPLES)
    text = st.text_area("Healthcare instruction", value=ex, height=110, placeholder="e.g. Apply the cream regularly.")
    if st.button("Analyze", type="primary"):
        if not text.strip():
            st.warning("Please enter an instruction.")
        else:
            with st.spinner("Analyzing…"):
                analyze(text.strip())
    if "last" in st.session_state:
        last = st.session_state["last"]
        st.markdown("**Instruction:** " + highlight(last["text"], last["res"]["hybrid"]["prediction"].get("ambiguous_phrase")),
                    unsafe_allow_html=True)
        render_three(last)


def page_compare():
    st.title("Model / System Comparison")
    st.table(pd.DataFrame({"System": ["Traditional NLP", "Standalone Llama", "Hybrid"],
                           "Technology": ["spaCy + Rules", "Llama 3.2", "NLP + Llama + Validation"]}))
    if "last" not in st.session_state:
        st.info("Analyze an instruction on the *Instruction Analyzer* page first; results will appear here side by side.")
        return
    last = st.session_state["last"]; res = last["res"]
    st.write("Instruction:", f"“{last['text']}”")
    rows = []
    if res["baseline"]:
        rows.append(("Traditional NLP", res["baseline"].prediction))
    if res["parsed"] and res["parsed"]["normalized"]:
        rows.append(("Standalone Llama", res["parsed"]["normalized"]))
    rows.append(("Hybrid", res["hybrid"]["prediction"]))
    st.dataframe(pd.DataFrame([{"System": n, "Label": p["label"], "Type": p["ambiguity_type"],
                                "Phrase": p["ambiguous_phrase"], "Explanation": p["explanation"],
                                "Clarification": p["clarification_needed"]} for n, p in rows]),
                 width="stretch", hide_index=True)
    if len(rows) < 3:
        st.warning("Standalone Llama has no usable result for this input (unavailable or invalid output).")


def page_dataset():
    st.title("Dataset: Healthcare Instruction Ambiguity Dataset (HIAD)")
    try:
        df = _dataset()
    except FileNotFoundError as exc:
        st.error(str(exc)); return
    st.caption("Custom synthetic research dataset written by the project author. Not collected from hospitals or "
               "healthcare professionals. Annotations need manual review before use as ground truth.")
    rep = validate_dataset(df)
    c = st.columns(4)
    c[0].metric("Samples", len(df)); c[1].metric("Validation errors", len(rep["errors"]))
    c[2].metric("Validation warnings", len(rep["warnings"])); c[3].metric("Unique instructions", df["instruction"].nunique())
    st.subheader("Category distribution")
    st.bar_chart(df.groupby(["ambiguity_type", "label"]).size().unstack(fill_value=0))
    st.subheader("Preview")
    pick = st.multiselect("Filter by ambiguity type", sorted(df["ambiguity_type"].unique()))
    view = df[df["ambiguity_type"].isin(pick)] if pick else df
    st.dataframe(view, width="stretch", hide_index=True)
    st.subheader("Sample instructions")
    st.dataframe(df.sample(8, random_state=1)[["instruction", "label", "ambiguity_type", "ambiguous_phrase"]],
                 width="stretch", hide_index=True)
    st.download_button("Download dataset (CSV)", df.to_csv(index=False), "healthcare_ambiguity_dataset.csv", "text/csv")


def page_eval():
    st.title("Evaluation")
    st.caption("Metrics use the HIAD annotations as ground truth. Nothing is estimated; systems that did not run are shown as not run.")
    use_llm = st.checkbox("Include Llama (requires Ollama running with the model downloaded)", value=True)
    if st.button("Run dataset evaluation", type="primary"):
        bar = st.progress(0.0, text="Evaluating…")
        try:
            pred_df, metrics, info = evaluate_dataset(use_llm=use_llm, progress=lambda p: bar.progress(p))
            save_results(pred_df, metrics, info)
            st.session_state["eval"] = (pred_df, metrics, info)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Evaluation failed: {exc}")
        bar.empty()
    if "eval" in st.session_state:
        pred_df, metrics, info = st.session_state["eval"]
    elif (RESULTS_DIR / "metrics.json").exists():
        pred_df = pd.read_csv(RESULTS_DIR / "predictions.csv", keep_default_na=False)
        metrics = json.loads((RESULTS_DIR / "metrics.json").read_text())
        info = json.loads((RESULTS_DIR / "run_info.json").read_text())
        st.info(f"Showing saved results from {info['started']}.")
    else:
        st.info("No results yet. Click “Run dataset evaluation”."); return
    if info["llm_requested"] and not info["llm_available"]:
        st.warning(f"Llama and hybrid were NOT evaluated: {info['llm_note']}")
    elif info["llm_failures"]:
        st.warning(f"{info['llm_failures']} Llama runs failed or returned invalid JSON (counted as errors).")
    rows = []
    for key, name in SYSTEMS.items():
        m = metrics[key]
        if m["status"] != "ok":
            rows.append({"System": name, "Status acc": "not run", "Status macro-F1": "not run",
                         "Type acc": "not run", "Type macro-F1": "not run", "Uncertain": "-", "Unusable": "-"}); continue
        s, t = m["status_detection"], m["type_classification"]
        rows.append({"System": name, "Status acc": f"{s['accuracy']:.3f}", "Status macro-F1": f"{s['macro_f1']:.3f}",
                     "Status macro-P": f"{s['macro_precision']:.3f}", "Status macro-R": f"{s['macro_recall']:.3f}",
                     "Type acc": f"{t['accuracy']:.3f}", "Type macro-F1": f"{t['macro_f1']:.3f}",
                     "Uncertain": str(m["n_uncertain"]), "Unusable": str(m["n_unusable"])})
    st.subheader("Comparison of the three configurations")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption("Baseline rules were developed while looking at this dataset, so its scores are optimistic and are not an "
               "estimate of performance on unseen text.")
    for key, name in SYSTEMS.items():
        if metrics[key]["status"] == "ok":
            st.subheader(name)
            a, b = st.columns(2)
            a.pyplot(confusion_fig(metrics[key]["status_detection"]["confusion_matrix"], "Status"))
            b.pyplot(confusion_fig(metrics[key]["type_classification"]["confusion_matrix"], "Ambiguity type"))
    st.download_button("Download predictions (CSV)", pred_df.to_csv(index=False), "predictions.csv", "text/csv")
    hp = RESULTS_DIR / "human_evaluation_template.csv"
    if hp.exists():
        st.download_button("Download human-evaluation template (CSV)", hp.read_text(encoding="utf-8"), "human_evaluation_template.csv", "text/csv")


def page_about():
    st.title("About")
    st.header("Research contribution")
    st.write("A controlled comparison of three configurations that share ONE local LLM (Llama 3.2 3B via Ollama): "
             "a rule-based spaCy baseline, standalone Llama, and a hybrid that fuses linguistic evidence with Llama output "
             "and abstains for human review when the evidence conflicts. It separates true ambiguity from underspecification.")
    st.header("Methodology")
    st.markdown("- Synthetic dataset HIAD (hand-written, single annotator, documented guidelines).\n"
                "- System 1: spaCy tokens/POS/dependencies + lexicon candidates + context checks.\n"
                "- System 2: Llama JSON output, parsed and normalized, no baseline input.\n"
                "- System 3: validated Llama output + baseline evidence + decision rules H0–H4.\n"
                "- Metrics: accuracy, macro precision/recall/F1, confusion matrices; human-rating template provided.")
    st.header("Limitations")
    st.markdown("- Synthetic, single-annotator data; the boundary between ambiguity and underspecification is partly "
                "context-dependent and the labels are benchmark annotations, not clinical judgments.\n"
                "- Rules were written with this dataset in view; baseline scores will not generalize as-is.\n"
                "- Pronoun resolution is a heuristic over a small product lexicon; spaCy cannot resolve every ambiguity.\n"
                "- A 3B model may produce inconsistent JSON; LLM confidence is self-reported, not calibrated.\n"
                "- Only sentence-level English instructions with the four categories are covered.")
    st.header("Safety disclaimer")
    st.warning(DISCLAIMER)


PAGES = {"Home": page_home, "Instruction Analyzer": page_analyzer, "Model/System Comparison": page_compare,
         "Dataset": page_dataset, "Evaluation": page_eval, "About": page_about}
st.sidebar.title("🩺 Navigation")
choice = st.sidebar.radio("Section", list(PAGES), label_visibility="collapsed")
st.sidebar.caption("Academic NLP prototype. Not medical advice.")
PAGES[choice]()
