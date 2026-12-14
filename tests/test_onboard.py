import json

import pytest

from tenanttune import config
from tenanttune.data.format import write_jsonl
from tenanttune.onboard import onboard
from tenanttune.registry import Registry

TRAIN = [{"input": "one", "output": "b"}, {"input": "two", "output": "a"}, {"input": "three", "output": "b"}]
TEST = [{"input": "four", "output": "a"}]


@pytest.fixture
def reg(tmp_path, monkeypatch):
    monkeypatch.setenv("TENANTTUNE_HOME", str(tmp_path / "workspace"))
    return Registry(config.registry_path())


@pytest.fixture
def tmp_src(tmp_path):
    src = tmp_path / "source"
    src.mkdir()
    write_jsonl(src / "train.jsonl", TRAIN)
    write_jsonl(src / "test.jsonl", TEST)
    return src


@pytest.fixture
def tmp_bad_src(tmp_src):
    write_jsonl(tmp_src / "test.jsonl", [{"input": "", "output": "a"}, {"input": "five"}])
    return tmp_src


def assert_untouched(reg, tenant_id):
    assert reg.get(tenant_id) is None
    assert not (config.home() / "data" / tenant_id).exists()


def test_onboard_classify(reg, tmp_src):
    key = onboard(reg, "bank_01", "SafeBank", "classify", tmp_src)
    t = reg.get("bank_01")
    assert t.status == "registered" and t.task_config["labels"] == ["a", "b"]
    assert (config.data_dir("bank_01") / "train.jsonl").exists() and key.startswith("tt_")


def test_onboard_invalid_is_atomic(reg, tmp_bad_src):
    with pytest.raises(ValueError) as error:
        onboard(reg, "bank_01", "SafeBank", "classify", tmp_bad_src)
    assert "row 1" in str(error.value) and "row 2" in str(error.value)
    assert_untouched(reg, "bank_01")


def test_test_label_not_in_train_rejected(reg, tmp_src):
    write_jsonl(tmp_src / "test.jsonl", [{"input": "four", "output": "unseen"}])
    with pytest.raises(ValueError, match="unseen"):
        onboard(reg, "bank_01", "SafeBank", "classify", tmp_src)
    assert_untouched(reg, "bank_01")


def test_json_extract_requires_fields(reg, tmp_src):
    rows = [{"input": "red kurta", "output": json.dumps({"colour": "red"})}]
    write_jsonl(tmp_src / "train.jsonl", rows)
    write_jsonl(tmp_src / "test.jsonl", rows)
    with pytest.raises(ValueError, match="fields"):
        onboard(reg, "shop_02", "TrendKart", "json_extract", tmp_src)
    assert_untouched(reg, "shop_02")
