# Healthcare Instruction Ambiguity Dataset (HIAD)

**File:** `data/healthcare_ambiguity_dataset.csv` · **Builder:** `data/build_dataset.py` · **Size:** 203 unique instructions

## Provenance (important)
HIAD is a **custom synthetic research dataset** written by the project author. It was **not** collected from hospitals,
clinics, patients or healthcare professionals, contains no real patient information, and was not reviewed by clinicians.
Items are wording exercises, not medical guidance; any quantity or interval in a "Clear" item (e.g. "one tablet every
8 hours") is a generic placeholder and must not be read as a recommendation. No specific drugs or doses are named.

## Creation
Instructions were written by hand per category (`data/build_dataset.py` holds the curated lists), then explanation and
clarification text was filled from fixed templates (`src/utils.py`) except where an item needed a custom explanation
(true-ambiguity items, a few notes). Automatic validation (`python -m src.utils` → `results/dataset_validation_report.md`)
checks schema, allowed values, duplicates, label↔phenomenon consistency, that each phrase occurs in its instruction,
and that Clear items carry no phrase/clarification. **These checks test internal consistency only. The labels are the
author's single-annotator judgments and must be manually reviewed before being treated as ground truth.**
One item (a mixed singular/plural reference example) was rewritten during development after it proved inconsistent with the guidelines.

## Distribution
| Ambiguity type | Ambiguous | Underspecified | Clear | Total |
|---|---:|---:|---:|---:|
| Temporal | 7 | 33 | – | 40 |
| Frequency | 4 | 36 | – | 40 |
| Quantity | 3 | 39 | – | 42 |
| Reference | 22 | 8 | – | 30 |
| None (Clear) | – | – | 51 | 51 |
| **Total** | 36 | 116 | 51 | **203** |

The recommended split (40/40/40/30/50) was followed approximately. True Ambiguity is rare outside Reference, so the
Ambiguous class is small for Temporal/Frequency/Quantity; per-class metrics for it are based on few items.

## Columns
`id, instruction, label (Ambiguous|Underspecified|Clear), ambiguity_type (Temporal|Frequency|Quantity|Reference|None),
phenomenon (True Ambiguity|Underspecification|Clear), ambiguous_phrase, ambiguity_explanation, expected_clarification, annotation_notes`.
`label` and `phenomenon` are redundant by design (Ambiguous↔True Ambiguity, Underspecified↔Underspecification, Clear↔Clear) and cross-checked.

## Annotation guidelines
1. **Ambiguous** – the wording allows two or more reasonable interpretations (e.g. a pronoun with two product antecedents;
   "at 10 on Friday" without am/pm; "biweekly"; "two drops in your eyes" = each or total).
2. **Underspecified** – information is missing but the sentence has one understandable general meaning
   ("regularly", "later", "a small amount", a pronoun with no antecedent).
3. **Clear** – sufficiently understandable from the sentence/context: explicit time, frequency or amount; a pronoun with one
   product antecedent; determiners ("this tablet"); body-part referents; "enough … to cover the area" (functional criterion);
   "as needed" only when bounded by an explicit interval; "some water" (not a medication quantity).
4. A vague word is **not** automatically ambiguous. Default for vague terms is Underspecified.
5. One issue per instruction; the phrase is the shortest span responsible. Reference ambiguity is judged on product
   antecedents in the same or the previous sentence.
6. Clarification requests never propose a dose, amount, time or treatment; they ask the author / an authorized professional.

## Examples
| Instruction | Label | Type | Phrase |
|---|---|---|---|
| Use the cream before bed. | Clear | None | – |
| Apply the cream regularly. | Underspecified | Frequency | regularly |
| Use the cream later. | Underspecified | Temporal | later |
| Apply a small amount. | Underspecified | Quantity | a small amount |
| Apply the cream and gel. Use it before bed. | Ambiguous | Reference | it |
| Take the tablet at 10 on Friday. | Ambiguous | Temporal | at 10 on Friday |
| Apply the cream to the rash. Use it before bed. | Clear | None | – (one product antecedent) |

## Known context-dependent cases
- "after that" and "Take it occasionally." are fragments without context; "it"/"that" lack an antecedent. The dominant issue
  was annotated; another annotator could label them differently.
- "as soon as possible", "most days", "a pea-sized amount" and "enough … to cover" are borderline between vague and acceptable.
- Real clinicians might treat some Underspecified items as Clear when the full prescription label is available.

## Limitations
Synthetic and single-annotator (no inter-annotator agreement); English only; single sentences or two-sentence contexts;
only four categories; lexical variety is limited (a few dozen patterns); rule-based and LLM systems can partly exploit
surface regularities of the author's wording; no clinician validation.
