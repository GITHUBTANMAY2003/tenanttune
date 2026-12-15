import pytest
from fastapi.testclient import TestClient

from tenanttune.config import MAX_INPUT_CHARS, MAX_NEW_TOKENS
from tenanttune.gateway.app import create_app
from tenanttune.gateway.backend import FakeBackend
from tenanttune.registry import Registry
from tenanttune.templates import build_messages

ADMIN_TOKEN = "admin-secret"
TENANTS = {
    "bank_01": ("classify", {"labels": ["a", "b"]}, "ready"),
    "shop_02": ("json_extract", {"fields": ["colour"], "instructions": "Be brief."}, "ready"),
    "legal_03": ("classify", {"labels": ["x", "y"]}, "trained"),
    "new_04": ("classify", {"labels": ["x"]}, "registered"),
}


class RecordingBackend(FakeBackend):
    def __init__(self):
        super().__init__()
        self.calls = []
        self.paths = {}

    async def generate(self, messages, adapter, max_tokens):
        self.calls.append((messages, adapter, max_tokens))
        return await super().generate(messages, adapter, max_tokens)

    async def load_adapter(self, name, path):
        self.paths[name] = path
        await super().load_adapter(name, path)


@pytest.fixture
def reg(tmp_path):
    return Registry(tmp_path / "registry.db")


@pytest.fixture
def keys(reg):
    keys = {}
    for tenant_id, (task_type, task_config, status) in TENANTS.items():
        keys[tenant_id] = reg.add_tenant(tenant_id, tenant_id, task_type, task_config)
        if status != "registered":
            reg.set_adapter(tenant_id, f"/adapters/{tenant_id}")
            reg.set_status(tenant_id, "trained")
        if status == "ready":
            reg.set_status(tenant_id, "ready")
    return keys


@pytest.fixture
def fake():
    return RecordingBackend()


@pytest.fixture
def client(reg, keys, fake):
    return TestClient(create_app(reg, fake, ADMIN_TOKEN))


def auth(key):
    return {"Authorization": f"Bearer {key}"}


def sync(client):
    return client.post("/admin/sync", headers={"X-Admin-Token": ADMIN_TOKEN})


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_predict_routes_to_own_adapter(client, keys):
    sync(client)
    r = client.post("/v1/predict", json={"input": "hi"}, headers=auth(keys["bank_01"]))
    assert r.status_code == 200 and r.json()["output"] == "bank_01|hi"
    r = client.post("/v1/predict", json={"input": "hi"}, headers=auth(keys["shop_02"]))
    assert r.status_code == 200 and r.json()["output"] == "shop_02|hi"


def test_predict_response_fields(client, keys):
    sync(client)
    body = client.post("/v1/predict", json={"input": "hi"}, headers=auth(keys["bank_01"])).json()
    assert set(body) == {"tenant_id", "output", "latency_ms"}
    assert body["tenant_id"] == "bank_01" and body["latency_ms"] >= 0


@pytest.mark.parametrize("tenant_id", ["bank_01", "shop_02"])
def test_backend_gets_training_prompt(client, keys, fake, tenant_id):
    sync(client)
    client.post("/v1/predict", json={"input": "red kurta"}, headers=auth(keys[tenant_id]))
    task_type, task_config, _ = TENANTS[tenant_id]
    assert fake.calls == [(build_messages(task_type, task_config, "red kurta"), tenant_id, MAX_NEW_TOKENS)]


@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": ""}, {"Authorization": "Bearer"}, {"Authorization": "Bearer "}, auth("tt_wrong")],
)
def test_missing_and_wrong_key_401(client, fake, headers):
    r = client.post("/v1/predict", json={"input": "hi"}, headers=headers)
    assert r.status_code == 401 and fake.calls == []


def test_key_without_bearer_scheme_401(client, keys, fake):
    for value in (keys["bank_01"], f"Basic {keys['bank_01']}"):
        r = client.post("/v1/predict", json={"input": "hi"}, headers={"Authorization": value})
        assert r.status_code == 401
    assert fake.calls == []


@pytest.mark.parametrize("extra", [{"tenant_id": "shop_02"}, {"model": "shop_02"}, {"adapter": "shop_02"}])
def test_extra_fields_rejected(client, keys, fake, extra):
    r = client.post("/v1/predict", json={"input": "hi", **extra}, headers=auth(keys["bank_01"]))
    assert r.status_code == 422 and fake.calls == []


@pytest.mark.parametrize("tenant_id, status", [("legal_03", "trained"), ("new_04", "registered")])
def test_not_ready_tenant_503(client, keys, fake, tenant_id, status):
    r = client.post("/v1/predict", json={"input": "hi"}, headers=auth(keys[tenant_id]))
    assert r.status_code == 503
    assert r.json() == {"detail": f"tenant {tenant_id} is not ready (status: {status})"}
    assert fake.calls == []


def test_ready_but_not_loaded_tenant_503(client, keys, fake):
    r = client.post("/v1/predict", json={"input": "hi"}, headers=auth(keys["bank_01"]))
    assert r.status_code == 503 and r.json() == {"detail": "tenant bank_01 is not loaded yet"}
    assert fake.calls == []
    sync(client)
    r = client.post("/v1/predict", json={"input": "hi"}, headers=auth(keys["bank_01"]))
    assert r.status_code == 200 and len(fake.calls) == 1


def test_empty_and_too_long_input_422(client, keys, fake):
    sync(client)
    for text in ("", "x" * (MAX_INPUT_CHARS + 1)):
        r = client.post("/v1/predict", json={"input": text}, headers=auth(keys["bank_01"]))
        assert r.status_code == 422
    assert fake.calls == []
    r = client.post("/v1/predict", json={"input": "x" * MAX_INPUT_CHARS}, headers=auth(keys["bank_01"]))
    assert r.status_code == 200


def test_admin_sync_requires_token_and_loads_ready(client, fake):
    for headers in ({}, {"X-Admin-Token": ""}, {"X-Admin-Token": "wrong"}):
        assert client.post("/admin/sync", headers=headers).status_code == 401
    assert fake.loaded == []
    r = sync(client)
    assert r.status_code == 200 and r.json() == {"loaded": ["bank_01", "shop_02"]}
    assert fake.loaded == ["bank_01", "shop_02"]
    assert fake.paths == {"bank_01": "/adapters/bank_01", "shop_02": "/adapters/shop_02"}


def test_admin_sync_loads_only_new_tenants(client, reg, fake):
    sync(client)
    assert sync(client).json() == {"loaded": []}
    reg.set_status("legal_03", "ready")
    assert sync(client).json() == {"loaded": ["legal_03"]}
    assert fake.loaded == ["bank_01", "shop_02", "legal_03"]


def test_empty_admin_token_rejected(reg):
    with pytest.raises(ValueError):
        create_app(reg, FakeBackend(), "")
