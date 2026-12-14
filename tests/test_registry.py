import pytest

from tenanttune.registry import Registry


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "registry.db"


@pytest.fixture
def reg(db_path):
    return Registry(db_path)


def test_add_and_get(reg):
    key = reg.add_tenant("bank_01", "SafeBank", "classify", {"labels": ["a", "b"]})
    assert key.startswith("tt_")
    t = reg.get("bank_01")
    assert t.status == "registered" and t.task_config == {"labels": ["a", "b"]}


def test_key_lookup_and_hash_only(reg, db_path):
    key = reg.add_tenant("bank_01", "SafeBank", "classify", {"labels": ["a"]})
    assert reg.get_by_api_key(key).tenant_id == "bank_01"
    assert reg.get_by_api_key("tt_wrong") is None
    assert key.encode() not in db_path.read_bytes()


def test_duplicate_id_rejected(reg):
    reg.add_tenant("bank_01", "SafeBank", "classify", {"labels": ["a"]})
    with pytest.raises(ValueError):
        reg.add_tenant("bank_01", "Other", "classify", {"labels": ["b"]})
    assert reg.get("bank_01").name == "SafeBank"


def test_bad_task_type_rejected(reg):
    with pytest.raises(ValueError):
        reg.add_tenant("bank_01", "SafeBank", "chat", {})
    assert reg.get("bank_01") is None


def test_status_transitions(reg):
    reg.add_tenant("bank_01", "SafeBank", "classify", {"labels": ["a"]})
    with pytest.raises(ValueError):
        reg.set_status("bank_01", "ready")
    assert reg.get("bank_01").status == "registered"
    for status in ["trained", "trained", "ready", "trained"]:
        reg.set_status("bank_01", status)
        assert reg.get("bank_01").status == status


def test_update_metrics_merges(reg):
    reg.add_tenant("bank_01", "SafeBank", "classify", {"labels": ["a"]})
    reg.update_metrics("bank_01", {"a": 1})
    reg.update_metrics("bank_01", {"b": 2})
    assert reg.get("bank_01").metrics == {"a": 1, "b": 2}


def test_list_filter_and_delete(reg):
    reg.add_tenant("bank_01", "SafeBank", "classify", {"labels": ["a"]})
    reg.add_tenant("shop_02", "TrendKart", "json_extract", {"fields": ["color"]})
    reg.set_status("bank_01", "trained")
    reg.set_status("bank_01", "ready")
    assert [t.tenant_id for t in reg.list()] == ["bank_01", "shop_02"]
    assert [t.tenant_id for t in reg.list("ready")] == ["bank_01"]
    reg.delete("bank_01")
    assert reg.get("bank_01") is None
    assert [t.tenant_id for t in reg.list()] == ["shop_02"]


def test_set_adapter_stores_path(reg):
    reg.add_tenant("bank_01", "SafeBank", "classify", {"labels": ["a"]})
    assert reg.get("bank_01").adapter_path is None
    reg.set_adapter("bank_01", "/adapters/bank_01")
    assert reg.get("bank_01").adapter_path == "/adapters/bank_01"


def test_bad_tenant_id_rejected(reg):
    with pytest.raises(ValueError, match="invalid tenant_id"):
        reg.get("../x")
    with pytest.raises(ValueError, match="invalid tenant_id"):
        reg.set_status("../x", "trained")
    with pytest.raises(ValueError, match="invalid tenant_id"):
        reg.update_metrics("../x", {"a": 1})
