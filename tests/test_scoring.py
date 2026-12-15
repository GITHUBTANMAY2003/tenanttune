import json

import pytest

from tenanttune.evaluation.scoring import (
    extract_json,
    normalize_label,
    normalize_value,
    score,
    score_classification,
    score_json,
)


@pytest.mark.parametrize("raw", ["Card Arrival.", " card_arrival ", "`card_arrival`", "card-arrival"])
def test_normalize_label_variants(raw):
    assert normalize_label(raw) == "card_arrival"


@pytest.mark.parametrize("raw", ['"Card Arrival."', '"card_arrival".', "'card arrival'\n"])
def test_normalize_label_quotes_and_dot_in_any_order(raw):
    assert normalize_label(raw) == "card_arrival"


def test_label_variants_count_as_correct():
    preds = ["Card Arrival.", " card_arrival ", "governing laws"]
    assert score_classification(preds, ["card_arrival", "card_arrival", "Governing Laws"]) == {"accuracy": 1.0, "n": 3}


def test_unknown_label_is_wrong():
    assert score_classification(["lost_card", "xyz"], ["lost_card", "card_arrival"])["accuracy"] == 0.5


def test_extract_json_handles_fences():
    assert extract_json('```json\n{"colour": "red"}\n```') == {"colour": "red"}
    assert extract_json('Sure! {"colour": "red"} hope that helps') == {"colour": "red"}


@pytest.mark.parametrize("text", ["not json", "", "{", "} {", '{"colour": red}', '["red"]', "null"])
def test_extract_json_returns_none_when_invalid(text):
    assert extract_json(text) is None


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, None),
        (1000, 1000.0),
        ("1000", 1000.0),
        (" 99.5 ", 99.5),
        (" Red ", "red"),
        ("nan", "nan"),
        ("", ""),
    ],
)
def test_normalize_value(value, expected):
    result = normalize_value(value)
    assert result == expected and type(result) is type(expected)


def test_score_json_invalid_counts_wrong():
    gold = json.dumps({"colour": "red", "price_max": 1000})
    r = score_json(["not json", '{"colour": "Red", "price_max": "1000"}'], [gold, gold], ["colour", "price_max"])
    assert r["valid_json_rate"] == 0.5 and r["exact_match"] == 0.5 and r["field_accuracy"]["colour"] == 0.5
    assert r["field_accuracy"]["price_max"] == 0.5 and r["n"] == 2


def test_score_json_invalid_is_wrong_even_for_null_fields():
    r = score_json(["not json"], ['{"colour": null}'], ["colour"])
    assert r == {"valid_json_rate": 0.0, "exact_match": 0.0, "field_accuracy": {"colour": 0.0}, "n": 1}


def test_score_json_fences_and_missing_keys():
    gold = json.dumps({"colour": "red", "brand": None})
    r = score_json(['```json\n{"colour": "red"}\n```', 'Here: {"brand": null}'], [gold, gold], ["colour", "brand"])
    assert r == {"valid_json_rate": 1.0, "exact_match": 0.5, "field_accuracy": {"colour": 0.5, "brand": 1.0}, "n": 2}


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        score_classification(["a"], ["a", "b"])
    with pytest.raises(ValueError):
        score_json(["{}"], [], ["colour"])
    with pytest.raises(ValueError):
        score("classify", {"labels": ["a"]}, ["a"], [])
    with pytest.raises(ValueError):
        score("json_extract", {"fields": ["colour"]}, ["{}"], [])


def test_empty_input_raises():
    with pytest.raises(ValueError):
        score_classification([], [])
    with pytest.raises(ValueError):
        score_json([], [], ["colour"])


def test_score_classify_primary_is_accuracy():
    r = score("classify", {"labels": ["a", "b"]}, ["a", "a"], ["a", "b"])
    assert r == {"accuracy": 0.5, "n": 2, "primary": 0.5}


def test_score_json_extract_primary_is_exact_match():
    golds = ['{"colour": "red", "brand": "nike"}'] * 2
    preds = ['{"colour": "red", "brand": "puma"}', golds[0]]
    r = score("json_extract", {"fields": ["colour", "brand"]}, preds, golds)
    assert r["primary"] == r["exact_match"] == 0.5
    assert r["field_accuracy"] == {"colour": 1.0, "brand": 0.5}


def test_score_unknown_task_type_raises():
    with pytest.raises(ValueError):
        score("translate", {}, ["a"], ["a"])
