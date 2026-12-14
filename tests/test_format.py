import json

from tenanttune.data.format import load_jsonl, split, stratified_sample, validate_examples, write_jsonl


def test_validate_catches_problems():
    rows = [{"input": "", "output": "a"}, {"input": "x", "output": "zzz"}, {"input": "y"}]
    errs = validate_examples(rows, "classify", {"labels": ["a", "b"]})
    assert len(errs) == 3


def test_validate_json_rows():
    good = {"input": "q", "output": json.dumps({"colour": "red", "price_max": None}, sort_keys=True)}
    bad = {"input": "q", "output": "{not json"}
    extra = {"input": "q", "output": json.dumps({"colour": "red", "size": "M"})}
    cfg = {"fields": ["colour", "price_max"]}
    assert validate_examples([good], "json_extract", cfg) == []
    assert len(validate_examples([bad, extra], "json_extract", cfg)) == 2


def test_split_deterministic_and_disjoint():
    rows = [{"input": f"text {i}", "output": "a"} for i in range(20)]
    train, test = split(rows, test_size=5, seed=7)
    assert split(rows, test_size=5, seed=7) == (train, test)
    assert len(test) == 5 and len(train) == 15
    train_inputs = {r["input"] for r in train}
    test_inputs = {r["input"] for r in test}
    assert train_inputs.isdisjoint(test_inputs)
    assert train_inputs | test_inputs == {r["input"] for r in rows}


def test_jsonl_roundtrip_unicode(tmp_path):
    path = tmp_path / "rows.jsonl"
    rows = [{"input": "मुझे लाल कुर्ता चाहिए", "output": "कुर्ता"}, {"input": "line one\nline two", "output": "a"}]
    write_jsonl(path, rows)
    assert load_jsonl(path) == rows
    assert "लाल कुर्ता" in path.read_text(encoding="utf-8")


def test_stratified_sample_keeps_every_label():
    rows = [{"input": f"common {i}", "output": "common"} for i in range(200)]
    rows += [{"input": f"medium {i}", "output": "medium"} for i in range(20)]
    rows += [{"input": "rare 0", "output": "rare"}]
    sample = stratified_sample(rows, 10)
    assert len(sample) == 10
    assert {r["output"] for r in sample} == {"common", "medium", "rare"}
