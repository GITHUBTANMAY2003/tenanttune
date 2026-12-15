import argparse
import json
import re
import shutil
import sqlite3
from contextlib import closing
from itertools import cycle, islice
from pathlib import Path

from tenanttune import config
from tenanttune.registry import Registry, Tenant

SOURCES = ("bank_01", "shop_02", "legal_03")
BENCH_ID = re.compile(r"bench_\d{3,}")


def bench_home() -> Path:
    home = config.home().resolve()
    if home.name.endswith("_bench"):
        raise ValueError(f"TENANTTUNE_HOME must be the real workspace, not {home}")
    return home.with_name(home.name + "_bench")


def open_bench_registry(sources: tuple[str, ...] = SOURCES) -> Registry:
    real_path = config.registry_path().resolve()
    if not real_path.is_file():
        raise ValueError(f"no registry found at {real_path}")
    bench_home().mkdir(parents=True, exist_ok=True)
    registry = Registry(bench_home() / "registry.db")
    with (
        closing(sqlite3.connect(f"{real_path.as_uri()}?mode=ro", uri=True)) as real,
        closing(sqlite3.connect(registry.db_path)) as copy,
    ):
        real.backup(copy)
    for tenant in registry.list():
        if tenant.tenant_id not in sources:
            registry.delete(tenant.tenant_id)
    return registry


def _adapters_dir(registry: Registry) -> Path:
    db_path = registry.db_path.resolve()
    if db_path.is_relative_to(config.home().resolve()):
        raise ValueError(f"{db_path} is in the real workspace, benchmark tenants need their own registry")
    return db_path.parent / "adapters"


def _load_source_keys(registry: Registry, sources: tuple[str, ...]) -> dict[str, str]:
    path = config.home() / "demo_keys.json"
    if not path.is_file():
        raise ValueError(f"no demo keys found at {path}")
    keys = json.loads(path.read_text(encoding="utf-8"))
    for source in sources:
        owner = registry.get_by_api_key(keys.get(source, ""))
        if owner is None or owner.tenant_id != source:
            raise ValueError(f"{path} has no valid key for {source!r}")
    return {source: keys[source] for source in sources}


def _load_source(registry: Registry, source: str) -> Tenant:
    tenant = registry.get(source)
    if tenant is None or tenant.status != "ready":
        raise ValueError(f"source tenant {source!r} is not ready")
    if not (Path(tenant.adapter_path) / "adapter_config.json").is_file():
        raise ValueError(f"source tenant {source!r} has no adapter in {tenant.adapter_path}")
    return tenant


def remove_bench_tenants(registry: Registry) -> int:
    adapters = _adapters_dir(registry)
    ids = [tenant.tenant_id for tenant in registry.list() if BENCH_ID.fullmatch(tenant.tenant_id)]
    for tenant_id in ids:
        registry.delete(tenant_id)
    for folder in adapters.glob("bench_*"):
        if BENCH_ID.fullmatch(folder.name):
            shutil.rmtree(folder)
    return len(ids)


def make_bench_tenants(registry: Registry, n_total: int, sources: tuple[str, ...] = SOURCES) -> dict[str, str]:
    adapters = _adapters_dir(registry)
    if n_total < len(sources):
        raise ValueError(f"n_total must be at least {len(sources)}, got {n_total}")
    keys = _load_source_keys(registry, sources)
    tenants = [_load_source(registry, source) for source in sources]

    remove_bench_tenants(registry)
    for number, source in enumerate(islice(cycle(tenants), n_total - len(sources)), start=1):
        tenant_id = f"bench_{number:03d}"
        shutil.copytree(source.adapter_path, adapters / tenant_id)
        name = f"{source.name} copy {number}"
        keys[tenant_id] = registry.add_tenant(tenant_id, name, source.task_type, source.task_config)
        registry.set_adapter(tenant_id, str(adapters / tenant_id))
        registry.update_metrics(tenant_id, {"bench_copy_of": source.tenant_id})
        registry.set_status(tenant_id, "trained")
        registry.set_status(tenant_id, "ready")
    return keys


def remove_bench_workspace() -> int:
    home = bench_home()
    if not home.exists():
        return 0
    removed = remove_bench_tenants(Registry(home / "registry.db"))
    shutil.rmtree(home)
    return removed


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--n", type=int)
    group.add_argument("--remove", action="store_true")
    args = parser.parse_args()
    if args.remove:
        print(f"removed {remove_bench_workspace()} benchmark tenants")
        return
    try:
        keys = make_bench_tenants(open_bench_registry(), args.n)
    except ValueError as error:
        raise SystemExit(f"benchmark setup failed: {error}")
    (bench_home() / "keys.json").write_text(json.dumps(keys, indent=2), encoding="utf-8")
    print(f"{len(keys)} tenants in {bench_home()}: {len(SOURCES)} real, {len(keys) - len(SOURCES)} copies")


if __name__ == "__main__":
    main()
