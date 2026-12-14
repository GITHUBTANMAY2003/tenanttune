import pytest

from tenanttune import config


def test_home_uses_env(tmp_path, monkeypatch):
    monkeypatch.setenv("TENANTTUNE_HOME", str(tmp_path / "ws"))
    assert config.home() == tmp_path / "ws" and (tmp_path / "ws").is_dir()

def test_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("TENANTTUNE_HOME", str(tmp_path))
    assert config.data_dir("bank_01") == tmp_path / "data" / "bank_01"
    assert config.adapter_dir("bank_01") == tmp_path / "adapters" / "bank_01"
    assert config.registry_path() == tmp_path / "registry.db"

@pytest.mark.parametrize("bad", ["../x", "Bank_01", "a", "x" * 33, "bank-01", ""])
def test_validate_tenant_id_rejects_bad_ids(bad):
    with pytest.raises(ValueError):
        config.validate_tenant_id(bad)
