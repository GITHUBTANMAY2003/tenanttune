import argparse
import json
import shutil
from pathlib import Path

from tenanttune import config
from tenanttune.data.format import load_jsonl, validate_examples
from tenanttune.registry import TASK_TYPES, Registry

FILES = ("train.jsonl", "test.jsonl")


def load_source(source_dir: Path) -> dict[str, list[dict]]:
    data = {}
    errors = []
    for name in FILES:
        try:
            rows = load_jsonl(source_dir / name)
        except (OSError, ValueError) as error:
            errors.append(f"{name}: cannot be read: {error}")
            continue
        if not rows:
            errors.append(f"{name}: has no rows")
        elif not all(isinstance(row, dict) for row in rows):
            errors.append(f"{name}: every line must be a JSON object")
        data[name] = rows
    if errors:
        raise ValueError("\n".join(errors))
    return data


def build_task_config(task_type: str, train: list[dict], fields: list[str] | None, instructions: str | None) -> dict:
    if task_type == "classify":
        outputs = [row.get("output") for row in train]
        task_config = {"labels": sorted({o for o in outputs if isinstance(o, str) and o.strip()})}
    elif fields:
        task_config = {"fields": fields}
    else:
        raise ValueError("fields are required for json_extract")
    if instructions:
        task_config["instructions"] = instructions
    return task_config


def onboard(
    registry: Registry,
    tenant_id: str,
    name: str,
    task_type: str,
    source_dir: Path,
    fields: list[str] | None = None,
    instructions: str | None = None,
) -> str:
    if registry.get(tenant_id) is not None:
        raise ValueError(f"tenant {tenant_id!r} already exists")
    if task_type not in TASK_TYPES:
        raise ValueError(f"invalid task_type {task_type!r}: use one of {TASK_TYPES}")
    target = config.home() / "data" / tenant_id
    if target.exists():
        raise ValueError(f"data folder {target} already exists")

    data = load_source(source_dir)
    task_config = build_task_config(task_type, data["train.jsonl"], fields, instructions)
    errors = []
    for file_name, rows in data.items():
        errors += [f"{file_name}: {error}" for error in validate_examples(rows, task_type, task_config)]
    if errors:
        raise ValueError("\n".join(errors))

    try:
        config.data_dir(tenant_id)
        for file_name in FILES:
            shutil.copyfile(source_dir / file_name, target / file_name)
        return registry.add_tenant(tenant_id, name, task_type, task_config)
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise


def load_keys(path: Path) -> dict:
    if not path.exists():
        return {}
    keys = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(keys, dict):
        raise ValueError(f"{path} is not a JSON object")
    return keys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tenant-id", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--task", choices=TASK_TYPES, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--fields")
    parser.add_argument("--instructions")
    parser.add_argument("--save-key", type=Path)
    args = parser.parse_args()
    fields = [f.strip() for f in args.fields.split(",") if f.strip()] if args.fields else None

    try:
        keys = load_keys(args.save_key) if args.save_key else {}
        registry = Registry(config.registry_path())
        api_key = onboard(registry, args.tenant_id, args.name, args.task, args.source, fields, args.instructions)
    except ValueError as error:
        raise SystemExit(f"onboarding failed:\n{error}")

    print(f"onboarded {args.tenant_id}, API key: {api_key}")
    if args.save_key:
        keys[args.tenant_id] = api_key
        args.save_key.write_text(json.dumps(keys, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
