import json
import random


def load_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _label_error(output: str, labels: list[str]) -> str | None:
    if output not in labels:
        return f"unknown label {output!r}"
    return None


def _json_error(output: str, fields: list[str]) -> str | None:
    try:
        obj = json.loads(output)
    except json.JSONDecodeError:
        return "output is not valid JSON"
    if not isinstance(obj, dict):
        return "output is not a JSON object"
    if set(obj) != set(fields):
        return f"output keys {sorted(obj)} do not match fields {sorted(fields)}"
    return None


def _row_error(row: dict, task_type: str, task_config: dict) -> str | None:
    for key in ("input", "output"):
        value = row.get(key)
        if not isinstance(value, str) or not value.strip():
            return f"{key} is missing, empty or not text"
    if task_type == "classify":
        return _label_error(row["output"], task_config["labels"])
    return _json_error(row["output"], task_config["fields"])


def validate_examples(rows, task_type, task_config) -> list[str]:
    if task_type not in ("classify", "json_extract"):
        raise ValueError(f"invalid task_type {task_type!r}")
    errors = []
    for number, row in enumerate(rows, start=1):
        error = _row_error(row, task_type, task_config)
        if error:
            errors.append(f"row {number}: {error}")
    return errors


def split(rows, test_size: int, seed: int = 42) -> tuple[list, list]:
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    return shuffled[test_size:], shuffled[:test_size]
