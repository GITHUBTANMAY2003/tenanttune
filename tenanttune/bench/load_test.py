import argparse
import asyncio
import csv
import json
import math
import os
import random
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from statistics import median

import httpx
from matplotlib.figure import Figure

from tenanttune import config
from tenanttune.bench.tenants import (
    SOURCES,
    bench_home,
    make_bench_tenants,
    open_bench_registry,
    remove_bench_workspace,
)
from tenanttune.data.format import load_jsonl
from tenanttune.registry import Registry

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
GATEWAY_URL = "http://localhost:9000"
PORTS = (8000, 9000)
N_LIST = "3,10,25,50"
N_REQUESTS = 400
N_WARMUP = 20
CONCURRENCY = 8
MAX_LORAS = 8
SWAP_ROUNDS = 10
SETTLE_SECONDS = 0.2
REQUEST_TIMEOUT = 120
SYNC_TIMEOUT = 600
STOP_SECONDS = 60

BLUE = "#2a78d6"
ORANGE = "#eb6834"
INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def pick_tenants(
    tenant_ids: list[str], n: int, hot_fraction: float = 0.2, hot_traffic: float = 0.8, seed: int = config.SEED
) -> list[str]:
    rng = random.Random(seed)
    n_hot = math.ceil(hot_fraction * len(tenant_ids))
    hot, cold = tenant_ids[:n_hot], tenant_ids[n_hot:]
    hot_requests = round(n * hot_traffic) if cold else n
    picks = []
    for group, count in ((hot, hot_requests), (cold, n - hot_requests)):
        if count <= len(group):
            picks += rng.sample(group, count)
        else:
            picks += group + rng.choices(group, k=count - len(group))
    rng.shuffle(picks)
    return picks


def group_by_inputs(inputs: dict[str, list[str]]) -> dict[tuple, list[str]]:
    groups = {}
    for tenant_id, texts in inputs.items():
        groups.setdefault(tuple(texts), []).append(tenant_id)
    return groups


def build_requests(inputs: dict[str, list[str]], n: int) -> list[tuple[str, str]]:
    groups = group_by_inputs(inputs)
    requests = []
    for number, (texts, tenant_ids) in enumerate(groups.items()):
        count = n // len(groups) + (number < n % len(groups))
        chosen = random.Random(config.SEED).choices(texts, k=count)
        requests += zip(pick_tenants(tenant_ids, count), chosen)
    random.Random(config.SEED).shuffle(requests)
    return requests


def load_inputs(registry: Registry, keys: dict[str, str]) -> dict[str, list[str]]:
    texts = {
        source: [row["input"] for row in load_jsonl(config.data_dir(source) / "test.jsonl")] for source in SOURCES
    }
    return {
        tenant_id: texts[registry.get(tenant_id).metrics.get("bench_copy_of", tenant_id)] for tenant_id in keys
    }


def percentile(values: list[float], share: float) -> float | None:
    if not values:
        return None
    return round(sorted(values)[math.ceil(share * len(values)) - 1], 1)


def auth(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


async def run_load_test(
    gateway_url: str,
    keys: dict[str, str],
    inputs: dict[str, list[str]],
    n_requests: int = N_REQUESTS,
    concurrency: int = CONCURRENCY,
) -> dict:
    latencies = []
    slots = asyncio.Semaphore(concurrency)

    async def send(client: httpx.AsyncClient, tenant_id: str, text: str) -> None:
        async with slots:
            start = time.perf_counter()
            try:
                response = await client.post(
                    f"{gateway_url}/v1/predict", json={"input": text}, headers=auth(keys[tenant_id])
                )
            except httpx.HTTPError:
                return
            if response.status_code == 200 and response.json()["tenant_id"] == tenant_id:
                latencies.append((time.perf_counter() - start) * 1000)

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        start = time.perf_counter()
        await asyncio.gather(*(send(client, *request) for request in build_requests(inputs, n_requests)))
        seconds = time.perf_counter() - start
    return {
        "p50_ms": percentile(latencies, 0.5),
        "p95_ms": percentile(latencies, 0.95),
        "rps": round(len(latencies) / seconds, 2),
        "errors": n_requests - len(latencies),
    }


def timed_request(client: httpx.Client, gateway_url: str, key: str, text: str) -> float:
    time.sleep(SETTLE_SECONDS)
    start = time.perf_counter()
    client.post(f"{gateway_url}/v1/predict", json={"input": text}, headers=auth(key)).raise_for_status()
    return (time.perf_counter() - start) * 1000


def measure_cold_warm(gateway_url: str, key: str, text: str) -> tuple[float, float]:
    with httpx.Client(timeout=REQUEST_TIMEOUT) as client:
        client.get(f"{gateway_url}/health")
        return timed_request(client, gateway_url, key, text), timed_request(client, gateway_url, key, text)


def measure_adapter_swap(
    gateway_url: str, keys: dict[str, str], inputs: dict[str, list[str]]
) -> tuple[float | None, float | None]:
    if len(keys) <= MAX_LORAS:
        return None, None
    target = next(iter(group_by_inputs(inputs).values()))[-1]
    text = inputs[target][0]
    others = [tenant_id for tenant_id in keys if tenant_id != target][:MAX_LORAS]
    results = []
    with httpx.Client(timeout=REQUEST_TIMEOUT) as client:
        timed_request(client, gateway_url, keys[target], text)
        for _ in range(SWAP_ROUNDS):
            for other in others:
                timed_request(client, gateway_url, keys[other], inputs[other][0])
            results.append(measure_cold_warm(gateway_url, keys[target], text))
    cold, warm = zip(*results)
    return round(median(cold), 1), round(median(warm), 1)


def gpu_memory_mb() -> int | None:
    if shutil.which("nvidia-smi") is None:
        return None
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    command = ["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return sum(int(line) for line in subprocess.check_output(command, text=True).split())


def folder_mb(folder: str) -> float:
    return round(sum(path.stat().st_size for path in Path(folder).rglob("*") if path.is_file()) / 2**20, 1)


def sync(gateway_url: str, admin_token: str) -> int:
    response = httpx.post(f"{gateway_url}/admin/sync", headers={"X-Admin-Token": admin_token}, timeout=SYNC_TIMEOUT)
    response.raise_for_status()
    return len(response.json()["loaded"])


def measure(registry: Registry, keys: dict[str, str], admin_token: str) -> dict:
    sync(GATEWAY_URL, admin_token)
    inputs = load_inputs(registry, keys)
    asyncio.run(run_load_test(GATEWAY_URL, keys, inputs, n_requests=N_WARMUP))
    result = asyncio.run(run_load_test(GATEWAY_URL, keys, inputs))
    gpu_mb = gpu_memory_mb()
    cold_ms, warm_ms = measure_adapter_swap(GATEWAY_URL, keys, inputs)
    disk_mb = sum(folder_mb(registry.get(tenant_id).adapter_path) for tenant_id in keys)
    return {
        "n_tenants": len(keys),
        **result,
        "gpu_mb": gpu_mb,
        "cold_ms": cold_ms,
        "warm_ms": warm_ms,
        "adapters_disk_mb": round(disk_mb, 1),
    }


def short(value: float) -> str:
    return f"{value:,.0f}" if value >= 100 else f"{value:.3g}"


def draw_chart(rows: list[dict], adapter_disk_mb: dict[str, float], path: Path) -> None:
    figure = Figure(figsize=(11, 8), facecolor="white", layout="constrained")
    axes = figure.subplots(2, 2).flatten()
    each_mb = max(adapter_disk_mb.values())
    panels = [
        ("Latency under load (ms)", [("p50_ms", "p50", 1), ("p95_ms", "p95", 1)], None),
        ("Throughput (requests per second)", [("rps", "requests per second", 1)], None),
        (
            "Adapter on the GPU or not (ms, one request at a time)",
            [("warm_ms", "warm: already on the GPU", 1), ("cold_ms", "cold: pushed off the GPU", 1)],
            f"Not measured up to {MAX_LORAS} tenants: every adapter fits on the GPU",
        ),
        (
            "Memory (GB)",
            [("gpu_mb", "GPU memory in use", 1024), ("adapters_disk_mb", "all adapters, size on disk", 1024)],
            f"vLLM reserves GPU memory at startup, so this line cannot show\n"
            f"what one adapter uses. Each adapter is about {each_mb:.0f} MB on disk",
        ),
    ]
    for axis, (title, lines, note) in zip(axes, panels):
        ends = [rows[-1][column] / divisor for column, _, divisor in lines if rows[-1][column] is not None]
        for (column, label, divisor), color in zip(lines, (BLUE, ORANGE)):
            points = [(row["n_tenants"], row[column] / divisor) for row in rows if row[column] is not None]
            if points:
                axis.plot(*zip(*points), color=color, linewidth=2, marker="o", markersize=8, label=label)
                value = points[-1][1]
                shift = 0 if len(ends) < 2 else 7 if value == max(ends) else -7
                axis.annotate(
                    short(value), points[-1], xytext=(9, shift), textcoords="offset points", va="center", color=INK
                )
        axis.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
        axis.set_xlabel(f"Number of tenants\n{note}" if note else "Number of tenants", color=MUTED, fontsize=9)
        counts = [row["n_tenants"] for row in rows]
        axis.set_xticks(counts)
        axis.set_xlim(0, counts[-1] * 1.12)
        axis.set_ylim(0, axis.get_ylim()[1] * 1.15)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED, length=0)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color(GRID)
        if len(lines) > 1 and axis.lines:
            axis.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper left", ncols=2)
    figure.savefig(path, dpi=150)


def save_results(rows: list[dict], adapter_disk_mb: dict[str, float]) -> None:
    folder = config.results_dir()
    settings = {
        "requests": N_REQUESTS,
        "concurrency": CONCURRENCY,
        "max_loras": MAX_LORAS,
        "cold_warm_rounds": SWAP_ROUNDS,
    }
    data = {"settings": settings, "adapter_disk_mb": adapter_disk_mb, "runs": rows}
    (folder / "bench.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    with open(folder / "bench.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    draw_chart(rows, adapter_disk_mb, folder / "bench.png")


def port_in_use(port: int) -> bool:
    try:
        socket.create_connection(("localhost", port), timeout=1).close()
    except OSError:
        return False
    return True


def start_server(script: str, env: dict[str, str]) -> None:
    result = subprocess.run(["bash", str(SCRIPTS / script)], env=env, start_new_session=True)
    if result.returncode:
        raise RuntimeError(f"{script} failed")


def is_running(pid: int) -> bool:
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(state) and not state.startswith("Z")


def stop_servers(logs: Path) -> None:
    for name in ("gateway", "vllm"):
        pid_file = logs / f"{name}.pid"
        if not pid_file.exists():
            continue
        pid = int(pid_file.read_text())
        if is_running(pid):
            group = os.getpgid(pid)
            os.kill(pid, signal.SIGTERM)
            deadline = time.monotonic() + STOP_SECONDS
            while is_running(pid) and time.monotonic() < deadline:
                time.sleep(0.5)
            if is_running(pid):
                os.killpg(group, signal.SIGKILL)
        pid_file.unlink()
        print(f"{name} stopped")


@contextmanager
def ignore_interrupts():
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def run_benchmark(counts: list[int]) -> list[dict]:
    for port in PORTS:
        if port_in_use(port):
            raise RuntimeError(f"port {port} is already in use, stop that server first")
    logs = Path(os.environ.get("LOG_DIR", "/kaggle/working")) / "bench_logs"
    logs.mkdir(parents=True, exist_ok=True)
    for pid_file in logs.glob("*.pid"):
        pid_file.unlink()
    admin_token = secrets.token_urlsafe(24)
    env = {**os.environ, "LOG_DIR": str(logs)}
    rows = []
    try:
        for n_tenants in sorted(set(counts)):
            print(f"\n{n_tenants} tenants", flush=True)
            registry = open_bench_registry()
            keys = make_bench_tenants(registry, n_tenants)
            if not rows:
                start_server("start_vllm.sh", env)
                gateway_env = {**env, "TENANTTUNE_HOME": str(bench_home()), "ADMIN_TOKEN": admin_token}
                start_server("start_gateway.sh", gateway_env)
            row = measure(registry, keys, admin_token)
            rows.append(row)
            print(json.dumps(row), flush=True)
            save_results(rows, {source: folder_mb(registry.get(source).adapter_path) for source in SOURCES})
    finally:
        with ignore_interrupts():
            try:
                stop_servers(logs)
            finally:
                print(f"removed {remove_bench_workspace()} benchmark tenants")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-list", default=N_LIST)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("benchmark stopped"))
    try:
        rows = run_benchmark([int(n) for n in args.n_list.split(",")])
    except (ValueError, RuntimeError, httpx.HTTPError) as error:
        raise SystemExit(f"benchmark failed: {error}")
    except KeyboardInterrupt:
        raise SystemExit("benchmark stopped")
    errors = sum(row["errors"] for row in rows)
    print(f"\nsaved bench.json, bench.csv and bench.png to {config.results_dir()}")
    if errors:
        raise SystemExit(f"{errors} requests failed")


if __name__ == "__main__":
    main()
