import pytest

from src.baseline_detector import detect

BENCHMARK = [
    ("Use the cream before bed.", "Clear", "None"),
    ("Apply the cream twice daily.", "Clear", "None"),
    ("Apply the cream regularly.", "Underspecified", "Frequency"),
    ("Use the cream later.", "Underspecified", "Temporal"),
    ("Apply a small amount.", "Underspecified", "Quantity"),
    ("Apply the cream and gel. Use it before bed.", "Ambiguous", "Reference"),
]


@pytest.mark.parametrize("text,label,typ", BENCHMARK)
def test_benchmark_examples(text, label, typ):
    r = detect(text)
    assert (r.label, r.ambiguity_type) == (label, typ)


@pytest.mark.parametrize("text", [
    "Apply the cream to the rash. Use it before bed.",       # one product antecedent
    "Take this tablet with food.",                            # determiner
    "Take the tablet with some water after dinner.",          # benign quantity noun
    "Take one tablet every 6 hours as needed.",               # bounded 'as needed'
    "Repeat the spray two hours later.",                      # anchored 'later'
    "Apply enough cream to cover the affected area.",         # functional criterion
    "Apply the cream to your hands. Wash them after applying.",  # body-part referent
])
def test_keyword_false_positives_avoided(text):
    r = detect(text)
    assert r.label == "Clear"
    assert r.rejected, "a keyword candidate should have been found and rejected by context analysis"


def test_phrase_and_texts_are_consistent():
    r = detect("Apply the cream regularly.")
    assert r.phrase == "regularly" and "regularly" in r.prediction["explanation"]
    assert r.prediction["clarification_needed"]


def test_clear_has_no_clarification():
    assert detect("Use the cream before bed.").prediction["clarification_needed"] is None


def test_true_ambiguity_pattern_vs_underspecification():
    assert detect("Take the tablet at 10 on Friday.").label == "Ambiguous"
    assert detect("Take the tablet at 10 pm on Friday.").label == "Clear"
    assert detect("Put two drops in your eyes.").label == "Ambiguous"
    assert detect("Apply two drops to each eye twice daily.").label == "Clear"


def test_pronoun_without_antecedent_is_underspecified_reference():
    r = detect("Take it before bed.")
    assert (r.label, r.ambiguity_type) == ("Underspecified", "Reference")


def test_plural_pronoun_coordinated_group_is_clear():
    assert detect("Apply the cream and the gel. Use them at bedtime.").label == "Clear"
