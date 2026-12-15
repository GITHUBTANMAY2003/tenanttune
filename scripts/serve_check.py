import json
import os
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tenanttune import config
from tenanttune.data.format import load_jsonl
from tenanttune.evaluation.scoring import extract_json, normalize_label, score
from tenanttune.registry import Registry, Tenant
from tenanttune.templates import build_messages

GATEWAY_URL = "http://localhost:9000"
VLLM_URL = os.environ.get("VLLM_URL", "http://127.0.0.1:8000")
N_EXAMPLES = 3
N_PROBES = 50


def predict(client: httpx.Client, key: str, body: dict) -> httpx.Response:
    return client.post(f"{GATEWAY_URL}/v1/predict", json=body, headers={"Authorization": f"Bearer {key}"})


def ask_adapter(client: httpx.Client, tenant: Tenant, text: str, adapter: str) -> str:
    body = {
        "model": adapter,
        "messages": build_messages(tenant.task_type, tenant.task_config, text),
        "temperature": 0,
        "repetition_penalty": 1.0,
        "max_tokens": config.MAX_NEW_TOKENS,
    }
    response = client.post(f"{VLLM_URL}/v1/chat/completions", json=body)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def uses_own_adapter(client: httpx.Client, tenant: Tenant, key: str, rows: list[dict], other_ids: list[str]) -> bool:
    remaining = set(other_ids)
    for row in rows[:N_PROBES]:
        if not remaining:
            break
        text = row["input"]
        own = ask_adapter(client, tenant, text, tenant.tenant_id)
        different = {other_id for other_id in remaining if ask_adapter(client, tenant, text, other_id) != own}
        if different:
            response = predict(client, key, {"input": text})
            if response.status_code != 200 or response.json()["output"] != own:
                return False
            remaining -= different
    if remaining:
        print(f"  no example tells this adapter apart from: {', '.join(sorted(remaining))}")
    return not remaining


def in_own_format(tenant: Tenant, output: str) -> bool:
    if tenant.task_type == "classify":
        return normalize_label(output) in {normalize_label(label) for label in tenant.task_config["labels"]}
    answer = extract_json(output)
    return answer is not None and set(answer) == set(tenant.task_config["fields"])


def check(name: str, ok: bool) -> bool:
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    return ok


def check_tenant(client: httpx.Client, tenant: Tenant, key: str, other_ids: list[str]) -> list[bool]:
    tenant_id = tenant.tenant_id
    rows = load_jsonl(config.data_dir(tenant_id) / "test.jsonl")
    print(f"\n{tenant_id} ({tenant.name})")
    outputs = []
    for row in rows[:N_EXAMPLES]:
        response = predict(client, key, {"input": row["input"]})
        if response.status_code != 200:
            return [check(f"{tenant_id}: prediction failed with {response.status_code}: {response.text}", False)]
        body = response.json()
        if body["tenant_id"] != tenant_id:
            return [check(f"{tenant_id}: key was answered as {body['tenant_id']}", False)]
        output = body["output"]
        outputs.append(output)
        correct = score(tenant.task_type, tenant.task_config, [output], [row["output"]])["primary"] == 1
        print(f"  input:    {row['input'][:100]!r}")
        print(f"  answer:   {output}")
        print(f"  expected: {row['output']}  ({'correct' if correct else 'different'}, {body['latency_ms']} ms)")

    switches = [
        predict(client, key, {"input": "hi", field: other_id})
        for field in ("tenant_id", "model", "adapter")
        for other_id in other_ids
    ]
    return [
        check(f"{tenant_id}: answers are in its own format", all(in_own_format(tenant, o) for o in outputs)),
        check(f"{tenant_id}: answers come from its own adapter", uses_own_adapter(client, tenant, key, rows, other_ids)),
        check(f"{tenant_id}: switching to another tenant is rejected", all(r.status_code == 422 for r in switches)),
    ]


def main():
    keys = json.loads((config.home() / "demo_keys.json").read_text(encoding="utf-8"))
    registry = Registry(config.registry_path())
    ready_ids = [tenant.tenant_id for tenant in registry.list("ready") if tenant.tenant_id in keys]
    results = []
    try:
        with httpx.Client(timeout=120) as client:
            wrong = predict(client, "tt_wrong", {"input": "hi"})
            results.append(check("wrong key is rejected", wrong.status_code == 401))
            for tenant_id in sorted(keys):
                tenant = registry.get_by_api_key(keys[tenant_id])
                if tenant is None or tenant.tenant_id != tenant_id:
                    results.append(check(f"{tenant_id}: demo key does not belong to this tenant", False))
                    continue
                other_ids = [other_id for other_id in ready_ids if other_id != tenant_id]
                results += check_tenant(client, tenant, keys[tenant_id], other_ids)
    except httpx.HTTPError as error:
        results.append(check(f"request failed: {error}", False))
    print(f"\n{sum(results)} of {len(results)} checks passed")
    raise SystemExit(not all(results))


if __name__ == "__main__":
    main()
