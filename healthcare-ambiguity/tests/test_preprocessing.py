from src.preprocessing import find_candidate_spans, get_nlp, preprocess


def test_spacy_loaded_once():
    assert get_nlp() is get_nlp()


def test_tokens_sentences_pos_dep():
    pt = preprocess("Apply the cream and gel. Use it before bed.")
    assert len(pt.sentences) == 2
    assert "cream" in pt.tokens and len(pt.pos_tags) == len(pt.tokens) == len(pt.dependencies)


def test_pronoun_identification_ignores_determiners():
    assert [p["text"].lower() for p in preprocess("Use it before bed.").pronouns] == ["it"]
    assert preprocess("Take this tablet with food.").pronouns == []


def test_noun_phrases_and_temporal_expressions():
    pt = preprocess("Take the tablet at 8 pm tomorrow.")
    assert any("tablet" in n["text"] for n in pt.noun_phrases)
    assert pt.temporal_expressions


def test_candidates_longest_match_and_types():
    spans = {c["text"].lower(): c["type"] for c in find_candidate_spans("Use it as soon as possible, a few times a week.")}
    assert spans["as soon as possible"] == "Temporal"
    assert spans["a few times a week"] == "Frequency"
