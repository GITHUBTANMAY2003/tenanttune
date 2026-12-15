import asyncio
import csv
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import Counter

import httpx
import pytest
import uvicorn

from tenanttune import config
from tenanttune.bench import load_test
from tenanttune.bench import tenants as bench
from tenanttune.data.format import write_jsonl
from tenanttune.gateway.app import create_app
from tenanttune.gateway.backend import BackendError, FakeBackend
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


class SlotBackend(FakeBackend):
    def __init__(self, slots=load_test.MAX_LORAS, swap_seconds=0.03):
        super().__init__()
        self.slots = slots
        self.swap_seconds = swap_seconds
        self.active = []
        self.calls = []
        self.running = 0
        self.most_running = 0
        self.broken = set()

    async def generate(self, messages, adapter, max_tokens):
        cold = adapter not in self.active
        self.calls.append((adapter, messages[-1]["content"], cold))
        self.active = [a for a in self.active if a != adapter][-(self.slots - 1) :] + [adapter]
        self.running += 1
        self.most_running = max(self.most_running, self.running)
        await asyncio.sleep(self.swap_seconds if cold else 0.001)
        self.running -= 1
        if adapter in self.broken:
            raise BackendError("model server returned an error (status 500)")
        return "a"


@pytest.fixture
def backend():
    return SlotBackend()


@pytest.fixture
def serve(real, backend):
    servers = []

    def start(n):
        registry = bench.open_bench_registry()
        keys = bench.make_bench_tenants(registry, n)
        app = create_app(registry, backend, "admin")
        server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="error"))
        thread = threading.Thread(target=server.run)
        thread.start()
        servers.append((server, thread))
        while not server.started:
            time.sleep(0.01)
        url = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
        assert load_test.sync(url, "admin") == n
        return url, keys, load_test.load_inputs(registry, keys)

    yield start
    for server, thread in servers:
        server.should_exit = True
        thread.join()


@pytest.fixture
def examples(real):
    for source in TASKS:
        rows = [{"input": f"{source} question {i}", "output": "a"} for i in range(5)]
        write_jsonl(config.data_dir(source) / "test.jsonl", rows)


def source_of(tenant_id):
    return tenant_id if tenant_id in TASKS else bench.SOURCES[(int(tenant_id[-3:]) - 1) % 3]


def test_pick_tenants_skew():
    ids = [f"t{i}" for i in range(10)]
    picks = load_test.pick_tenants(ids, 10_000)
    hot_share = sum(p in ids[:2] for p in picks) / len(picks)
    assert 0.77 < hot_share < 0.83 and set(picks) == set(ids)
    assert picks == load_test.pick_tenants(ids, 10_000)


@pytest.mark.parametrize("n", [3, 10, 25, 50])
def test_requests_cover_every_tenant_with_the_same_task_mix(n):
    ids = [*bench.SOURCES, *(f"bench_{i:03d}" for i in range(1, n - 2))]
    inputs = {i: [f"{source_of(i)} question {k}" for k in range(5)] for i in ids}
    requests = load_test.build_requests(inputs, 400)
    assert len(requests) == 400 and {tenant_id for tenant_id, _ in requests} == set(ids)
    assert all(text in inputs[tenant_id] for tenant_id, text in requests)
    assert set(Counter(source_of(tenant_id) for tenant_id, _ in requests).values()) == {133, 134}
    three = {i: inputs[i] for i in bench.SOURCES}
    assert Counter(text for _, text in requests) == Counter(text for _, text in load_test.build_requests(three, 400))


def test_load_inputs_uses_real_examples_of_the_source(examples, registry):
    keys = bench.make_bench_tenants(registry, 5)
    inputs = load_test.load_inputs(registry, keys)
    assert set(inputs) == set(keys)
    assert inputs["bench_002"] == inputs["shop_02"] == [f"shop_02 question {i}" for i in range(5)]


def test_run_load_test_against_gateway(examples, serve, backend):
    url, keys, inputs = serve(10)
    result = asyncio.run(load_test.run_load_test(url, keys, inputs, n_requests=60))
    assert set(result) == {"p50_ms", "p95_ms", "rps", "errors"}
    assert result["errors"] == 0 and result["rps"] > 0 and 0 < result["p50_ms"] <= result["p95_ms"]
    assert len(backend.calls) == 60 and {call[0] for call in backend.calls} == set(keys)
    assert 2 <= backend.most_running <= load_test.CONCURRENCY


def test_run_load_test_counts_errors(examples, serve, backend):
    url, keys, inputs = serve(3)
    backend.broken = {"shop_02"}
    result = asyncio.run(load_test.run_load_test(url, keys, inputs, n_requests=30))
    assert result["errors"] == 10 and result["p50_ms"] > 0


def test_run_load_test_with_gateway_down():
    keys = {"bank_01": "k"}
    result = asyncio.run(load_test.run_load_test("http://127.0.0.1:9", keys, {"bank_01": ["hi"]}, n_requests=5))
    assert result == {"p50_ms": None, "p95_ms": None, "rps": 0.0, "errors": 5}


def test_timed_request_pauses_before_the_timer_starts(monkeypatch):
    events = []
    clock = iter([10.0, 10.5])

    class Client:
        def post(self, url, json, headers):
            events.append("request")
            return httpx.Response(200, request=httpx.Request("POST", url))

    monkeypatch.setattr(load_test.time, "sleep", lambda seconds: events.append(("pause", seconds)))
    monkeypatch.setattr(load_test.time, "perf_counter", lambda: events.append("timer") or next(clock))
    assert load_test.timed_request(Client(), "http://gateway", "key", "hi") == 500
    assert events == [("pause", 0.2), "timer", "request", "timer"]


def test_adapter_swap_times_a_really_evicted_adapter(examples, serve, backend, monkeypatch):
    monkeypatch.setattr(load_test, "SWAP_ROUNDS", 3)
    monkeypatch.setattr(load_test, "SETTLE_SECONDS", 0)
    url, keys, inputs = serve(10)
    cold, warm = load_test.measure_adapter_swap(url, keys, inputs)
    target, text, _ = backend.calls[0]
    target_calls = [call for call in backend.calls if call[0] == target]
    assert target == "bench_007" and {call[1] for call in target_calls} == {text}
    assert [call[2] for call in target_calls[1:]] == [True, False] * load_test.SWAP_ROUNDS
    assert cold - warm > 15


def test_adapter_swap_is_skipped_when_every_adapter_fits(examples, serve, backend):
    url, keys, inputs = serve(load_test.MAX_LORAS)
    assert load_test.measure_adapter_swap(url, keys, inputs) == (None, None) and backend.calls == []


def test_max_loras_matches_start_script():
    script = (load_test.SCRIPTS / "start_vllm.sh").read_text()
    assert int(re.search(r"--max-loras (\d+)", script)[1]) == load_test.MAX_LORAS


def test_gpu_memory_reads_only_the_gpu_in_use(monkeypatch):
    commands = []
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(load_test.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(load_test.subprocess, "check_output", lambda cmd, text: commands.append(cmd) or "13120\n")
    assert load_test.gpu_memory_mb() == 13120 and "--id=0" in commands[0]
    monkeypatch.setattr(load_test.shutil, "which", lambda name: None)
    assert load_test.gpu_memory_mb() is None


ROWS = [
    {"n_tenants": 3, "p50_ms": 200.0, "p95_ms": 400.0, "rps": 20.0, "errors": 0, "gpu_mb": 13000, "cold_ms": None, "warm_ms": None, "adapters_disk_mb": 222.0},
    {"n_tenants": 10, "p50_ms": 210.0, "p95_ms": 450.0, "rps": 19.0, "errors": 0, "gpu_mb": 13010, "cold_ms": 90.0, "warm_ms": 60.0, "adapters_disk_mb": 740.0},
]


@pytest.mark.parametrize("gpu", [13000, None])
def test_save_results(home, gpu):
    rows = [{**row, "gpu_mb": gpu} for row in ROWS]
    for _ in range(2):
        load_test.save_results(rows, {"bank_01": 74.0})
    saved = json.loads((home / "results" / "bench.json").read_text())
    assert saved["runs"] == rows and saved["adapter_disk_mb"] == {"bank_01": 74.0}
    with open(home / "results" / "bench.csv", newline="") as f:
        table = list(csv.DictReader(f))
    assert [row["n_tenants"] for row in table] == ["3", "10"] and table[0]["cold_ms"] == ""
    assert (home / "results" / "bench.png").read_bytes().startswith(b"\x89PNG")


@pytest.fixture
def fake_servers(examples, monkeypatch, tmp_path):
    events = []
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(load_test, "port_in_use", lambda port: False)
    monkeypatch.setattr(load_test, "start_server", lambda script, env: events.append((script, env)))
    monkeypatch.setattr(load_test, "stop_servers", lambda logs: events.append("stopped"))
    monkeypatch.setattr(load_test, "measure", lambda registry, keys, token: {**ROWS[0], "n_tenants": len(keys)})
    return events


def test_benchmark_runs_every_count_and_cleans_up(home, fake_servers):
    before = snapshot(home)
    load_test.run_benchmark([10, 3, 10])
    (vllm, _), (gateway, env), *rest = fake_servers
    assert (vllm, gateway, rest) == ("start_vllm.sh", "start_gateway.sh", ["stopped"])
    assert env["TENANTTUNE_HOME"] == str(home.with_name("workspace_bench")) and env["ADMIN_TOKEN"]
    assert [run["n_tenants"] for run in json.loads((home / "results" / "bench.json").read_text())["runs"]] == [3, 10]
    assert not bench.bench_home().exists()
    after = snapshot(home)
    assert {k: after.pop(f"results/bench.{k}") is not None for k in ("json", "csv", "png")} and after == before


@pytest.mark.parametrize("stage", ["start_vllm.sh", "start_gateway.sh", "measure", "stop"])
def test_benchmark_cleans_up_after_failure(home, fake_servers, monkeypatch, stage):
    def fail(*args):
        raise KeyboardInterrupt

    def start(script, env):
        fail() if script == stage else None

    if stage == "measure":
        monkeypatch.setattr(load_test, "measure", fail)
    elif stage == "stop":
        monkeypatch.setattr(load_test, "stop_servers", fail)
    else:
        monkeypatch.setattr(load_test, "start_server", start)
    with pytest.raises(KeyboardInterrupt):
        load_test.run_benchmark([3])
    assert stage == "stop" or fake_servers[-1] == "stopped"
    assert not bench.bench_home().exists()


@pytest.mark.parametrize("error, message", [(KeyboardInterrupt(), "stopped"), (RuntimeError("boom"), "failed: boom")])
def test_cli_reports_failures_without_a_traceback(monkeypatch, error, message):
    def fail(counts):
        raise error

    previous = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(load_test, "run_benchmark", fail)
    monkeypatch.setattr(sys, "argv", ["load_test"])
    try:
        with pytest.raises(SystemExit, match=message):
            load_test.main()
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_benchmark_leaves_running_servers_alone(home, fake_servers, monkeypatch):
    monkeypatch.setattr(load_test, "port_in_use", lambda port: port == 8000)
    with pytest.raises(RuntimeError, match="8000"):
        load_test.run_benchmark([3])
    assert fake_servers == [] and not bench.bench_home().exists()


def test_start_and_stop_real_process(tmp_path, monkeypatch):
    (tmp_path / "start.sh").write_text('nohup sleep 100 > /dev/null 2>&1 < /dev/null &\necho $! > "$LOG_DIR/vllm.pid"\n')
    monkeypatch.setattr(load_test, "SCRIPTS", tmp_path)
    load_test.start_server("start.sh", {**os.environ, "LOG_DIR": str(tmp_path)})
    pid = int((tmp_path / "vllm.pid").read_text())
    assert load_test.is_running(pid) and os.getpgid(pid) != os.getpgrp()
    load_test.stop_servers(tmp_path)
    assert not load_test.is_running(pid) and not (tmp_path / "vllm.pid").exists()
    load_test.stop_servers(tmp_path)


def test_stop_kills_a_server_that_ignores_the_first_signal(tmp_path, monkeypatch):
    monkeypatch.setattr(load_test, "STOP_SECONDS", 1)
    code = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print(1, flush=True); time.sleep(100)"
    process = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, start_new_session=True)
    process.stdout.readline()
    (tmp_path / "vllm.pid").write_text(str(process.pid))
    load_test.stop_servers(tmp_path)
    assert process.wait(timeout=5) == -signal.SIGKILL


def test_failed_start_script_raises(tmp_path, monkeypatch):
    (tmp_path / "bad.sh").write_text("exit 1\n")
    monkeypatch.setattr(load_test, "SCRIPTS", tmp_path)
    with pytest.raises(RuntimeError, match="bad.sh"):
        load_test.start_server("bad.sh", dict(os.environ))
