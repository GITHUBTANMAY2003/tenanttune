import argparse
import json
from pathlib import Path

from tenanttune import config
from tenanttune.data.format import load_jsonl
from tenanttune.evaluation.scoring import score
from tenanttune.registry import Registry
from tenanttune.templates import build_messages

N_SAMPLES = 20


def generate(conversations: list[list[dict]], adapter_name: str, adapter_path: Path) -> tuple[list[str], list[str]]:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(
        config.BASE_MODEL,
        dtype="float16",
        enable_lora=True,
        max_lora_rank=config.LORA_R,
        max_model_len=config.MAX_SEQ_LEN,
    )
    params = SamplingParams(temperature=0, max_tokens=config.MAX_NEW_TOKENS)
    base = llm.chat(conversations, params)
    adapter = llm.chat(conversations, params, lora_request=LoRARequest(adapter_name, 1, str(adapter_path)))
    return [out.outputs[0].text for out in base], [out.outputs[0].text for out in adapter]


def update_registry(registry: Registry, tenant_id: str, base: dict, adapter: dict) -> None:
    registry.update_metrics(tenant_id, {"eval": {"base": base, "adapter": adapter}})
    status = registry.get(tenant_id).status
    if adapter["primary"] > base["primary"]:
        if status != "ready":
            registry.set_status(tenant_id, "ready")
        return
    print(f"WARNING: the adapter did not beat the base model, {tenant_id} is not ready")
    if status == "ready":
        registry.set_status(tenant_id, "trained")


def evaluate(tenant_id: str, adapter_path: str | None = None, limit: int | None = None) -> dict:
    registry = Registry(config.registry_path())
    tenant = registry.get(tenant_id)
    if tenant is None:
        raise ValueError(f"unknown tenant {tenant_id!r}")
    if not (adapter_path or tenant.adapter_path):
        raise ValueError(f"tenant {tenant_id!r} has no adapter: train it first")
    path = Path(adapter_path or tenant.adapter_path).resolve()
    if not (path / "adapter_config.json").is_file():
        raise ValueError(f"no adapter found in {path}")

    rows = load_jsonl(config.data_dir(tenant_id) / "test.jsonl")[:limit]
    conversations = [build_messages(tenant.task_type, tenant.task_config, row["input"]) for row in rows]
    golds = [row["output"] for row in rows]
    base_preds, adapter_preds = generate(conversations, tenant_id, path)

    result = {
        "base": score(tenant.task_type, tenant.task_config, base_preds, golds),
        "adapter": score(tenant.task_type, tenant.task_config, adapter_preds, golds),
        "samples": [
            {"input": row["input"], "gold": row["output"], "base_pred": base_pred, "adapter_pred": adapter_pred}
            for row, base_pred, adapter_pred in zip(rows[:N_SAMPLES], base_preds, adapter_preds)
        ],
    }
    out = config.results_dir() / f"eval_{path.name if adapter_path else tenant_id}.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    if not adapter_path:
        update_registry(registry, tenant_id, result["base"], result["adapter"])
    print(f"saved to {out}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tenant", required=True)
    parser.add_argument("--adapter-path")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    result = evaluate(args.tenant, args.adapter_path, args.limit)
    print(json.dumps({"base": result["base"], "adapter": result["adapter"]}, indent=2))


if __name__ == "__main__":
    main()
