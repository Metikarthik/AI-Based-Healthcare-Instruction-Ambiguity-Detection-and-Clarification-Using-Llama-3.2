import pandas as pd

from src.llm_analyzer import PROMPT_TEMPLATE
from src.utils import find_phrase, load_dataset, validate_dataset


def test_dataset_valid_and_large_enough():
    df = load_dataset()
    rep = validate_dataset(df)
    assert rep["errors"] == []
    assert len(df) >= 200


def test_no_duplicates_and_phrase_present():
    df = load_dataset()
    assert df["instruction"].str.lower().is_unique
    for _, r in df[df["label"] != "Clear"].iterrows():
        assert find_phrase(r["instruction"], r["ambiguous_phrase"])


def test_distribution_and_labels():
    df = load_dataset()
    counts = df["ambiguity_type"].value_counts()
    assert counts["Temporal"] >= 40 and counts["Frequency"] >= 40 and counts["Quantity"] >= 40
    assert counts["Reference"] >= 30 and counts["None"] >= 50
    assert set(df["label"]) == {"Ambiguous", "Underspecified", "Clear"}
    assert (df[df["label"] == "Clear"]["ambiguity_type"] == "None").all()


def test_benchmark_examples_present():
    s = set(load_dataset()["instruction"])
    for t in ["Use the cream before bed.", "Apply the cream regularly.", "Apply the cream and gel. Use it before bed."]:
        assert t in s


def test_few_shot_examples_not_in_dataset():
    s = set(load_dataset()["instruction"])
    for line in PROMPT_TEMPLATE.splitlines():
        if line.startswith("Instruction:") and "{instruction}" not in line:
            assert line.replace("Instruction: ", "") not in s


def test_validator_catches_corruption():
    df = load_dataset().copy()
    df.loc[0, "ambiguous_phrase"] = "not in sentence"
    df.loc[1, "label"] = "Clear"
    df = pd.concat([df, df.iloc[[2]]])
    errs = " ".join(validate_dataset(df)["errors"])
    assert "not found" in errs and "inconsistent" in errs and "Duplicate" in errs
