import json
import sys

import pytest

from tenanttune import config
from tenanttune.bench import tenants as bench
from tenanttune.registry import Registry

TASKS = {
    "bank_01": ("classify", {"labels": ["a", "b"]}),
    "shop_02": ("json_extract", {"fields": ["colour"], "instructions": "Be brief."}),
    "legal_03": ("classify", {"labels": ["x"]}),
}


def snapshot(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "workspace"
    monkeypatch.setenv("TENANTTUNE_HOME", str(home))
    return home


@pytest.fixture
def real(home):
    registry = Registry(config.registry_path())
    keys = {}
    for tenant_id, (task_type, task_config) in TASKS.items():
        adapter = config.adapter_dir(tenant_id)
        (adapter / "adapter_config.json").write_text("{}")
        (adapter / "adapter_model.safetensors").write_text(f"weights of {tenant_id}")
        keys[tenant_id] = registry.add_tenant(tenant_id, tenant_id.upper(), task_type, task_config)
        registry.set_adapter(tenant_id, str(adapter))
        registry.set_status(tenant_id, "trained")
        registry.set_status(tenant_id, "ready")
    (home / "demo_keys.json").write_text(json.dumps(keys))
    return registry


@pytest.fixture
def registry(real):
    return bench.open_bench_registry()


def bench_ids(registry):
    return [t.tenant_id for t in registry.list() if t.tenant_id.startswith("bench_")]


def test_bench_workspace_is_outside_the_real_one(home, registry):
    assert bench.bench_home() == home.with_name("workspace_bench")
    assert registry.db_path.parent == bench.bench_home()
    assert not registry.db_path.is_relative_to(home)


def test_make_creates_copies_round_robin(real, registry):
    keys = bench.make_bench_tenants(registry, 10)
    ids = [f"bench_{i:03d}" for i in range(1, 8)]
    assert bench_ids(registry) == ids and set(keys) == {*TASKS, *ids}
    assert [registry.get(i).metrics["bench_copy_of"] for i in ids[:4]] == ["bank_01", "shop_02", "legal_03", "bank_01"]
    for tenant_id in ids:
        tenant = registry.get(tenant_id)
        source = tenant.metrics["bench_copy_of"]
        assert tenant.status == "ready" and (tenant.task_type, tenant.task_config) == TASKS[source]
        assert tenant.adapter_path == str(bench.bench_home() / "adapters" / tenant_id)
        assert snapshot(bench.bench_home() / "adapters" / tenant_id) == snapshot(config.adapter_dir(source))


def test_returned_keys_open_their_own_tenant(registry):
    for tenant_id, key in bench.make_bench_tenants(registry, 10).items():
        assert registry.get_by_api_key(key).tenant_id == tenant_id


def test_making_again_leaves_no_duplicates(registry):
    bench.make_bench_tenants(registry, 10)
    bench.make_bench_tenants(registry, 10)
    assert len(bench_ids(registry)) == 7
    bench.make_bench_tenants(registry, 5)
    assert bench_ids(registry) == ["bench_001", "bench_002"]
    assert sorted(p.name for p in (bench.bench_home() / "adapters").iterdir()) == ["bench_001", "bench_002"]


def test_only_sources_makes_no_copies(registry):
    assert set(bench.make_bench_tenants(registry, 3)) == set(TASKS) and bench_ids(registry) == []


def test_remove_deletes_only_bench_tenants(registry):
    bench.make_bench_tenants(registry, 10)
    assert bench.remove_bench_tenants(registry) == 7
    assert [t.tenant_id for t in registry.list()] == sorted(TASKS)
    assert list((bench.bench_home() / "adapters").iterdir()) == []
    assert bench.remove_bench_tenants(registry) == 0


def test_real_workspace_is_never_changed(home, real):
    before = snapshot(home)
    for _ in range(2):
        registry = bench.open_bench_registry()
        bench.make_bench_tenants(registry, 10)
        bench.remove_bench_tenants(registry)
    assert snapshot(home) == before


def test_real_registry_is_refused(home, real):
    before = snapshot(home)
    for registry in (real, Registry(home / "other.db")):
        with pytest.raises(ValueError):
            bench.make_bench_tenants(registry, 10)
        with pytest.raises(ValueError):
            bench.remove_bench_tenants(registry)
    (home / "other.db").unlink()
    assert snapshot(home) == before


def test_bench_registry_holds_only_the_sources(real):
    real.add_tenant("other_04", "Other", "classify", {"labels": ["a"]})
    assert [t.tenant_id for t in bench.open_bench_registry().list()] == sorted(TASKS)


@pytest.mark.parametrize("problem", ["too_few", "not_ready", "no_adapter", "no_key", "wrong_key"])
def test_bad_setup_fails_before_changing_anything(home, real, registry, problem):
    bench.make_bench_tenants(registry, 5)
    keys_file = home / "demo_keys.json"
    keys = json.loads(keys_file.read_text())
    if problem == "not_ready":
        registry.set_status("shop_02", "trained")
    elif problem == "no_adapter":
        (config.adapter_dir("shop_02") / "adapter_config.json").unlink()
    elif problem == "no_key":
        keys_file.write_text(json.dumps({"bank_01": keys["bank_01"]}))
    elif problem == "wrong_key":
        keys_file.write_text(json.dumps({**keys, "shop_02": keys["bank_01"]}))
    with pytest.raises(ValueError):
        bench.make_bench_tenants(registry, 2 if problem == "too_few" else 10)
    assert bench_ids(registry) == ["bench_001", "bench_002"]


def test_missing_real_registry_fails(home):
    with pytest.raises(ValueError):
        bench.open_bench_registry()
    assert not bench.bench_home().exists()


def test_bench_workspace_as_home_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("TENANTTUNE_HOME", str(tmp_path / "workspace_bench"))
    with pytest.raises(ValueError):
        bench.bench_home()


def run_cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["tenants", *args])
    bench.main()


def test_cli_makes_and_removes(home, real, monkeypatch, capsys):
    before = snapshot(home)
    run_cli(monkeypatch, "--n", "10")
    run_cli(monkeypatch, "--n", "10")
    keys = json.loads((bench.bench_home() / "keys.json").read_text())
    registry = Registry(bench.bench_home() / "registry.db")
    assert len(keys) == 10 and all(registry.get_by_api_key(key).tenant_id == i for i, key in keys.items())
    run_cli(monkeypatch, "--remove")
    assert not bench.bench_home().exists()
    run_cli(monkeypatch, "--remove")
    out = capsys.readouterr().out
    assert "removed 7 benchmark tenants" in out and not any(key in out for key in keys.values())
    assert snapshot(home) == before
