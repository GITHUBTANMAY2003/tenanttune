import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from tenanttune.config import BASE_MODEL, MAX_NEW_TOKENS
from tenanttune.gateway import app as gateway
from tenanttune.gateway.backend import VLLMBackend
from tenanttune.registry import Registry
from tenanttune.templates import build_messages

URL = "http://vllm:8000"
MESSAGES = [{"role": "user", "content": "hi"}]
ALREADY_LOADED = {
    "error": {
        "message": "The lora adapter 'bank_01' has already been loaded. If you want to load the adapter in place,"
        " set 'load_inplace' to True.",
        "type": "InvalidUserInput",
        "param": None,
        "code": 400,
    }
}


def completion(text):
    return httpx.Response(200, json={"choices": [{"index": 0, "message": {"role": "assistant", "content": text}}]})


def make_backend(handler, base_url=URL):
    return VLLMBackend(base_url, httpx.AsyncClient(transport=httpx.MockTransport(handler)))


def replying(response, requests=None):
    def handler(request):
        if requests is not None:
            requests.append((request.method, str(request.url), json.loads(request.content)))
        return response

    return handler


def refuse(request):
    raise httpx.ConnectError("connection refused", request=request)


def time_out(request):
    raise httpx.ReadTimeout("timed out", request=request)


@pytest.mark.parametrize("adapter, model", [("bank_01", "bank_01"), (None, BASE_MODEL)])
def test_generate_sends_model_and_settings(adapter, model):
    requests = []
    backend = make_backend(replying(completion("card_arrival"), requests))
    assert asyncio.run(backend.generate(MESSAGES, adapter, MAX_NEW_TOKENS)) == "card_arrival"
    body = {"model": model, "messages": MESSAGES, "temperature": 0, "repetition_penalty": 1.0, "max_tokens": 128}
    assert requests == [("POST", f"{URL}/v1/chat/completions", body)]


def test_generate_overrides_server_repetition_penalty():
    requests = []
    asyncio.run(make_backend(replying(completion("a"), requests)).generate(MESSAGES, "bank_01", 128))
    assert requests[0][2]["repetition_penalty"] == 1.0


def test_load_adapter_sends_name_and_path():
    requests = []
    backend = make_backend(replying(httpx.Response(200, text="Success"), requests), base_url=URL + "/")
    asyncio.run(backend.load_adapter("bank_01", "/adapters/bank_01"))
    body = {"lora_name": "bank_01", "lora_path": "/adapters/bank_01"}
    assert requests == [("POST", f"{URL}/v1/load_lora_adapter", body)]


def test_already_loaded_adapter_is_success():
    backend = make_backend(replying(httpx.Response(400, json=ALREADY_LOADED)))
    asyncio.run(backend.load_adapter("bank_01", "/adapters/bank_01"))


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(400, json={"error": {"message": "Both 'lora_name' and 'lora_path' must be provided."}}),
        httpx.Response(404, json={"detail": "Not Found"}),
        httpx.Response(500, text="already broken"),
    ],
)
def test_load_adapter_error_raises(response):
    with pytest.raises(RuntimeError, match=str(response.status_code)):
        asyncio.run(make_backend(replying(response)).load_adapter("bank_01", "/adapters/bank_01"))


@pytest.mark.parametrize("status", [400, 404, 500])
def test_generate_error_raises(status):
    backend = make_backend(replying(httpx.Response(status, json=ALREADY_LOADED)))
    with pytest.raises(RuntimeError, match=str(status)):
        asyncio.run(backend.generate(MESSAGES, "bank_01", 128))


@pytest.mark.parametrize("handler", [refuse, time_out])
def test_unreachable_server_raises(handler):
    backend = make_backend(handler)
    with pytest.raises(RuntimeError, match="cannot reach"):
        asyncio.run(backend.generate(MESSAGES, "bank_01", 128))
    with pytest.raises(RuntimeError, match="cannot reach"):
        asyncio.run(backend.load_adapter("bank_01", "/adapters/bank_01"))


@pytest.mark.parametrize("response", [httpx.Response(200, text="oops"), httpx.Response(200, json={"choices": []})])
def test_unexpected_response_raises(response):
    with pytest.raises(RuntimeError, match="unexpected"):
        asyncio.run(make_backend(replying(response)).generate(MESSAGES, "bank_01", 128))


@pytest.fixture
def reg(tmp_path):
    return Registry(tmp_path / "registry.db")


@pytest.fixture
def key(reg):
    key = reg.add_tenant("bank_01", "SafeBank", "classify", {"labels": ["a", "b"]})
    reg.set_adapter("bank_01", "/adapters/bank_01")
    reg.set_status("bank_01", "trained")
    reg.set_status("bank_01", "ready")
    return key


def sync(client):
    return client.post("/admin/sync", headers={"X-Admin-Token": "admin"})


def predict(client, key):
    return client.post("/v1/predict", json={"input": "hi"}, headers={"Authorization": f"Bearer {key}"})


def test_gateway_predicts_through_vllm(reg, key):
    requests = []
    client = TestClient(gateway.create_app(reg, make_backend(replying(completion("a"), requests)), "admin"))
    assert sync(client).json() == {"loaded": ["bank_01"]}
    r = predict(client, key)
    assert r.status_code == 200 and r.json()["output"] == "a"
    assert requests[1][2]["model"] == "bank_01"
    assert requests[1][2]["messages"] == build_messages("classify", {"labels": ["a", "b"]}, "hi")


@pytest.mark.parametrize("failure", [refuse, time_out, replying(httpx.Response(500, text="Traceback secret"))])
def test_gateway_returns_502_when_vllm_fails(reg, key, failure):
    handler = {"current": replying(httpx.Response(200, text="Success"))}
    client = TestClient(gateway.create_app(reg, make_backend(lambda request: handler["current"](request)), "admin"))
    sync(client)
    handler["current"] = failure
    r = predict(client, key)
    assert r.status_code == 502 and r.json()["detail"].startswith(("cannot reach", "model server"))
    assert "secret" not in r.text


def test_failed_sync_returns_502_and_can_be_retried(reg, key):
    handler = {"current": refuse}
    client = TestClient(gateway.create_app(reg, make_backend(lambda request: handler["current"](request)), "admin"))
    assert sync(client).status_code == 502
    assert predict(client, key).status_code == 503
    handler["current"] = replying(httpx.Response(200, text="Success"))
    assert sync(client).json() == {"loaded": ["bank_01"]}


@pytest.mark.parametrize("url", [None, "http://other:1234"])
def test_main_runs_gateway_on_port_9000(tmp_path, monkeypatch, url):
    calls = []
    monkeypatch.setenv("TENANTTUNE_HOME", str(tmp_path))
    monkeypatch.setenv("ADMIN_TOKEN", "admin")
    monkeypatch.delenv("VLLM_URL", raising=False)
    if url:
        monkeypatch.setenv("VLLM_URL", url)
    monkeypatch.setattr(gateway, "create_app", lambda registry, backend, token: (registry, backend, token))
    monkeypatch.setattr(gateway.uvicorn, "run", lambda app, **kwargs: calls.append((app, kwargs)))
    gateway.main()
    (registry, backend, token), kwargs = calls[0]
    assert registry.db_path == tmp_path / "registry.db" and token == "admin" and kwargs == {"port": 9000}
    assert isinstance(backend, VLLMBackend) and backend.base_url == (url or "http://127.0.0.1:8000")
