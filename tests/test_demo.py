import json

import httpx
import pytest
from fastapi.testclient import TestClient

from tenanttune import config
from tenanttune.demo import app as demo
from tenanttune.gateway.app import create_app
from tenanttune.gateway.backend import BackendError, FakeBackend
from tenanttune.registry import Registry

ADMIN = {"X-Admin-Token": "admin"}
TENANTS = {
    "bank_01": ("SafeBank", "classify", {"labels": ["a", "b"]}),
    "legal_03": ("LexFirm", "classify", {"labels": ["x"]}),
    "shop_02": ("TrendKart", "json_extract", {"fields": ["colour"]}),
}


class Backend(FakeBackend):
    def __init__(self):
        super().__init__()
        self.calls = []
        self.broken = False

    async def generate(self, messages, adapter, max_tokens):
        self.calls.append(adapter)
        if self.broken:
            raise BackendError("cannot reach the model server")
        return await super().generate(messages, adapter, max_tokens)


def save_eval(tenant_id, n=20):
    samples = [
        {
            "input": f"question {i}",
            "gold": f"gold {i}",
            "base_pred": f"base {i}",
            "adapter_pred": f"{tenant_id}|question {i}" if i != 1 else "older answer",
        }
        for i in range(n)
    ]
    scores = {"base": {"primary": 0.412, "n": 500}, "adapter": {"primary": 0.906, "n": 500}, "samples": samples}
    (config.results_dir() / f"eval_{tenant_id}.json").write_text(json.dumps(scores))


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TENANTTUNE_HOME", str(tmp_path))
    return tmp_path


@pytest.fixture
def keys(home):
    registry = Registry(config.registry_path())
    keys = {}
    for tenant_id, (name, task_type, task_config) in TENANTS.items():
        keys[tenant_id] = registry.add_tenant(tenant_id, name, task_type, task_config)
        registry.set_adapter(tenant_id, f"/adapters/{tenant_id}")
        registry.set_status(tenant_id, "trained")
        registry.set_status(tenant_id, "ready")
        save_eval(tenant_id)
    (home / "demo_keys.json").write_text(json.dumps(keys))
    return keys


@pytest.fixture
def backend():
    return Backend()


@pytest.fixture
def client(keys, backend):
    client = TestClient(create_app(Registry(config.registry_path()), backend, "admin"))
    client.post("/admin/sync", headers=ADMIN)
    return client


@pytest.fixture
def companies(keys):
    return demo.load_companies()


def test_companies_have_three_first_examples_and_full_scores(companies):
    assert list(companies) == ["SafeBank", "LexFirm", "TrendKart"]
    bank = companies["SafeBank"]
    assert [example["input"] for example in bank.examples] == ["question 0", "question 1", "question 2"]
    assert bank.scores == "Full test set (500 examples), accuracy: base model 41.2%, company adapter 90.6%"
    assert "exact match" in companies["TrendKart"].scores


def test_long_examples_are_shortened_visibly(companies):
    bank = companies["SafeBank"]
    assert demo.example_choices(bank)[0] == ("question 0", 0)
    bank.examples[0]["input"] = "word " * 100
    label, number = demo.example_choices(bank)[0]
    assert number == 0 and len(label) <= demo.LABEL_LENGTH and label.endswith("word ...")


def test_only_ready_companies_are_listed(keys):
    Registry(config.registry_path()).set_status("legal_03", "trained")
    assert list(demo.load_companies()) == ["SafeBank", "TrendKart"]


def test_company_never_prints_its_key(companies, keys):
    assert not any(key in repr(companies) for key in keys.values())


@pytest.mark.parametrize("problem", ["no_keys_file", "no_eval", "wrong_key", "none_ready"])
def test_bad_setup_is_reported(home, keys, problem):
    if problem == "no_keys_file":
        (home / "demo_keys.json").unlink()
    elif problem == "no_eval":
        (config.results_dir() / "eval_shop_02.json").unlink()
    elif problem == "wrong_key":
        (home / "demo_keys.json").write_text(json.dumps({**keys, "shop_02": "tt_wrong"}))
    else:
        for tenant_id in keys:
            Registry(config.registry_path()).set_status(tenant_id, "trained")
    with pytest.raises(ValueError) as error:
        demo.load_companies()
    assert not any(key in str(error.value) for key in keys.values())


def test_saved_example_shows_recorded_base_and_matching_live_answer(client, companies, backend):
    answer = demo.answer(client, companies["TrendKart"], "question 0")
    assert (answer.base, answer.live, answer.correct) == ("base 0", "shop_02|question 0", "gold 0")
    assert answer.match == demo.MATCHES and answer.status.endswith(" ms")
    assert backend.calls == ["shop_02"]


def test_saved_example_shows_when_live_answer_differs_from_evaluation(client, companies):
    answer = demo.answer(client, companies["SafeBank"], "question 1")
    assert answer.live == "bank_01|question 1" and "Differs" in answer.match and "older answer" in answer.match


def test_typed_question_shows_only_the_live_answer(client, companies):
    for text in ("my own question", "question 7"):
        answer = demo.answer(client, companies["SafeBank"], text)
        assert answer.live == f"bank_01|{text}"
        assert answer.base == (
            "Not run for typed questions. For security, a client can never choose the model: live requests always go"
            " through this company's adapter. Base answers exist only for saved test examples, recorded during evaluation."
        )
        assert answer.correct == (
            "No correct answer to compare: your text is not from the test set, so it has no label."
            " Judge the adapter's answer yourself."
        )
        assert answer.match == ""


@pytest.mark.parametrize("text", ["", "   ", "x" * (config.MAX_INPUT_CHARS + 1)])
def test_bad_text_gets_a_short_message_without_a_request(client, companies, backend, text):
    answer = demo.answer(client, companies["SafeBank"], text)
    assert answer.live == "" and str(config.MAX_INPUT_CHARS) in answer.status and backend.calls == []


def test_gateway_errors_are_short_messages(client, companies, backend):
    backend.broken = True
    answer = demo.answer(client, companies["SafeBank"], "question 0")
    assert answer.live == "" and answer.match == ""
    assert answer.status == "Request failed (502): cannot reach the model server"
    Registry(config.registry_path()).set_status("bank_01", "trained")
    assert "503" in demo.answer(client, companies["SafeBank"], "hi").status


@pytest.mark.parametrize("failure", ["down", "not_json"])
def test_gateway_down_or_broken_is_a_short_message(companies, failure):
    def handler(request):
        if failure == "down":
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(500, text="Traceback secret")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    answer = demo.answer(client, companies["SafeBank"], "hi")
    assert answer.live == "" and answer.status in (demo.GATEWAY_DOWN, "Request failed (500)")


def test_wrong_key_is_rejected(client, companies, backend, keys):
    text = demo.try_wrong_key(client, companies["SafeBank"])
    assert "Rejected with 401" in text and "missing or invalid API key" in text
    assert backend.calls == [] and not any(key in text for key in keys.values())


def test_asking_for_another_company_is_rejected(client, companies, backend, keys):
    text = demo.try_other_company(client, companies["SafeBank"], companies["TrendKart"])
    assert "Rejected with 422" in text and '"tenant_id": "shop_02"' in text
    assert backend.calls == [] and not any(key in text for key in keys.values())


def test_isolation_failure_is_not_hidden(companies):
    reply = httpx.Response(200, json={"tenant_id": "shop_02", "output": "a", "latency_ms": 1})
    client = httpx.Client(transport=httpx.MockTransport(lambda request: reply))
    assert "NOT REJECTED" in demo.try_wrong_key(client, companies["SafeBank"])


def test_main_needs_a_running_gateway(keys, monkeypatch):
    monkeypatch.setattr(demo, "GATEWAY_URL", "http://127.0.0.1:9")
    with pytest.raises(SystemExit, match="gateway"):
        demo.main()


class FakePage:
    def __init__(self, share_url):
        self.share_url = share_url
        self.events = []

    def launch(self, **kwargs):
        self.options = kwargs
        return None, "http://127.0.0.1:7860", self.share_url

    def block_thread(self):
        self.events.append("running")

    def close(self):
        self.events.append("closed")


def test_run_page_prints_a_new_password_once(capsys):
    passwords = []
    for _ in range(2):
        page = FakePage("https://abc.gradio.live")
        demo.run_page(page)
        user, password = page.options["auth"]
        out = capsys.readouterr().out
        assert user == "demo" and len(password) >= 16 and out.count(password) == 1
        assert "https://abc.gradio.live" in out and page.options["share"] is True and page.events == ["running"]
        passwords.append(password)
    assert passwords[0] != passwords[1]


def test_run_page_stops_without_a_share_link(capsys):
    page = FakePage(None)
    with pytest.raises(SystemExit, match="share link"):
        demo.run_page(page)
    assert page.events == ["closed"] and page.options["auth"][1] not in capsys.readouterr().out
