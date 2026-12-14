import json

from tenanttune.data.format import validate_examples
from tenanttune.data.shop_generator import FIELDS, HINGLISH_WORDS, generate


def test_deterministic():
    assert generate(50, seed=1) == generate(50, seed=1)


def test_outputs_valid():
    for r in generate(300, seed=3):
        obj = json.loads(r["output"])
        assert sorted(obj) == FIELDS
        if obj["price_min"] is not None and obj["price_max"] is not None:
            assert obj["price_min"] <= obj["price_max"]


def test_hinglish_share():
    rows = generate(500, seed=4)
    share = sum(any(w in r["input"].lower() for w in HINGLISH_WORDS) for r in rows) / len(rows)
    assert share >= 0.3


def test_passes_validation():
    assert validate_examples(generate(100, seed=5), "json_extract", {"fields": FIELDS}) == []
