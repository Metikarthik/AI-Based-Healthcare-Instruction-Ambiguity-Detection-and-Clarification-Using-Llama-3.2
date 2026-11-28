# AI-Based Healthcare Instruction Ambiguity Detection and Clarification Using Llama 3.2
*A comparative study of traditional NLP and hybrid NLP approaches.*

> **Safety disclaimer.** Academic NLP research prototype. It analyzes the *wording* of healthcare instructions only. It is not
> a diagnosis, prescription or treatment tool and never suggests doses or schedules. When an instruction is unclear, ask an
> authorized healthcare professional.

## Overview
The system finds unclear wording in written healthcare instructions, names the responsible phrase, classifies it
(Temporal / Frequency / Quantity / Reference), distinguishes **Ambiguous** (≥2 readings) from **Underspecified** (information
missing, one general meaning) and **Clear**, explains the issue and drafts a safe clarification request. Three configurations
share ONE local LLM (Llama 3.2 3B via Ollama) and are compared on a custom synthetic dataset.

**Problem.** Phrases like "apply regularly", "use it later" or "use it" (after two products) can be misunderstood.
**Objectives.** Detect and classify such wording; build an annotated dataset; integrate Llama 3.2 with NLP; generate safe
clarifications; compare Traditional NLP, standalone Llama and Hybrid with real metrics.
**Domain.** Healthcare communication (medical/healthcare instructions), chosen because small wording gaps matter and the
vocabulary is constrained enough for a rule-based baseline.

## Systems
| System | Technology | Module |
|---|---|---|
| 1 Traditional NLP | spaCy + rules + context checks | `src/baseline_detector.py`, `src/preprocessing.py` |
| 2 Standalone Llama | Llama 3.2 (Ollama), sees only the instruction | `src/llm_analyzer.py`, `src/output_parser.py` |
| 3 Hybrid | baseline evidence + validated Llama output + decision rules | `src/hybrid_analyzer.py` |

```
Instruction ─► spaCy preprocessing ─► rule baseline (1) ─┐
     └──────► Llama 3.2 ─► JSON parse/validate (2) ──────┴─► hybrid decision rules H0–H4 (3)
```
- **Baseline:** a lexicon hit is only a *candidate*; context analysis checks explicit time anchors, explicit frequencies,
  functional criteria ("enough … to cover"), non-medication nouns ("some water") and pronoun antecedents (previous + current
  sentence, small product lexicon). Separate functions: candidate detection, context analysis, classification, final decision.
- **Llama:** `POST /api/generate`, `format: json`, `temperature: 0`. Its raw text is parsed with Pydantic into three preserved
  versions: *raw text*, *normalized* (this is the System-2 prediction) and *validated* (documented consistency corrections with
  `original_prediction`, `corrected_prediction`, `validation_applied`, `validation_reason`). Nothing is silently altered.
- **Hybrid:** H0 Llama unusable → baseline only; H1 agree → accept; H2 same type/different label → annotation rules
  (vague word = Underspecified, structural pattern or ≥2 antecedents = Ambiguous); H3 different types → accept only with
  structural or baseline-supported evidence; H4 otherwise (including Clear-vs-issue) → **Uncertain, human review requested**.
  The hybrid reuses the same Llama response as System 2 (one LLM call per instruction).

## Dataset (HIAD)
`data/healthcare_ambiguity_dataset.csv` — 203 hand-written **synthetic** instructions (Temporal 40, Frequency 40, Quantity 42,
Reference 30, Clear 51). Not collected from hospitals or clinicians; single annotator; see `data/dataset_documentation.md`
for guidelines, examples, context-dependent cases and limitations. Validate with `python -m src.utils`
(report in `results/dataset_validation_report.md`). **Review the labels manually before treating them as ground truth.**

## Installation (Windows)
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```
(macOS/Linux: `source venv/bin/activate`.) `.env` is included; copy `.env.example` if you delete it:
```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2
```

### Ollama setup
Install Ollama from https://ollama.com, start it, then download the model once (the app never downloads models itself):
```bash
ollama pull llama3.2
```
No API keys, accounts or paid services are used.

## Run
```bash
streamlit run app.py          # dashboard
python -m pytest              # tests (Ollama is mocked; no LLM needed)
python -m src.evaluation      # full evaluation (needs Ollama); add --no-llm for baseline only
python data/build_dataset.py  # regenerate the CSV (overwrites it)
```
If Ollama is missing, not running, or the model is not downloaded, the app shows the reason and the traditional baseline keeps working.

## Evaluation
`src/evaluation.py` scores all three systems against the dataset labels: status (Clear/Ambiguous/Underspecified: accuracy,
macro precision/recall/F1, confusion matrix) and ambiguity type (on items that have a type). Hybrid "Uncertain" outputs, invalid
and unavailable Llama runs are counted as incorrect and reported separately. Outputs go to `results/` (`predictions.csv`,
`metrics.json`, `run_info.json`, `human_evaluation_template.csv` with 1–5 rating columns for correctness, explanation quality,
clarification usefulness, linguistic consistency, safety). LLM confidence is self-reported and not a calibrated probability.

### Results obtained so far (honest status)
| System | Status acc. | Status macro-F1 | Type acc. | Type macro-F1 |
|---|---:|---:|---:|---:|
| Traditional NLP (spaCy + rules) | 0.995 | 0.995 | 0.993 | 0.996 |
| Standalone Llama 3.2 | **not run** | **not run** | **not run** | **not run** |
| Hybrid NLP + Llama | **not run** | **not run** | **not run** | **not run** |

Llama and Hybrid have no numbers because Ollama was not available in the environment where this project was built; the code
path was verified only with mocked responses. Run `python -m src.evaluation` (or the Evaluation page) locally to produce them.
**Read the baseline row with care:** the rules were written while looking at this dataset, so near-perfect scores show the rules
fit the author's wording, not that the method generalizes. The single baseline error (HIAD-150, "Apply that after showering.")
is a spaCy tagging limitation (`that` tagged as determiner). A fair estimate needs unseen, independently written items.
Human-evaluation ratings have not been collected.

## Limitations
Synthetic single-annotator data; the ambiguity/underspecification boundary is partly context-dependent; the benchmark labels
are not clinical judgments; the pronoun heuristic uses a small product lexicon and cannot resolve all coreference; a 3B model can
return inconsistent JSON (handled and counted); English, sentence-level, four categories only; no clinician validation.

## Project structure
`app.py` · `src/{preprocessing,baseline_detector,llm_analyzer,output_parser,hybrid_analyzer,evaluation,utils}.py` ·
`tests/` (56 tests) · `data/` · `results/`.
