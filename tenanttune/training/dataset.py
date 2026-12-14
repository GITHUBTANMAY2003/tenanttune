from tenanttune.registry import Tenant
from tenanttune.templates import build_messages


def to_prompt_completion(rows: list[dict], tenant: Tenant) -> list[dict]:
    return [
        {
            "prompt": build_messages(tenant.task_type, tenant.task_config, row["input"]),
            "completion": [{"role": "assistant", "content": row["output"]}],
        }
        for row in rows
    ]
