import json
import random
from collections import Counter
from pathlib import Path

from tenanttune.config import SEED

TRAIN_SIZE = 3000
TEST_SIZE = 500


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


def stratified_sample(rows: list[dict], size: int, seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    shuffled = rng.sample(rows, len(rows))
    totals = Counter(row["output"] for row in rows)
    seen = Counter()
    ranked = []
    for row in shuffled:
        label = row["output"]
        ranked.append((seen[label] / totals[label], row))
        seen[label] += 1
    ranked.sort(key=lambda item: item[0])
    sample = [row for _, row in ranked[:size]]
    rng.shuffle(sample)
    return sample


def save_dataset(out: Path, train_rows: list[dict], test_rows: list[dict]) -> None:
    train = stratified_sample(train_rows, TRAIN_SIZE)
    test = random.Random(SEED).sample(test_rows, min(TEST_SIZE, len(test_rows)))
    labels = sorted({row["output"] for row in train})
    for name, rows in (("train", train), ("test", test)):
        errors = validate_examples(rows, "classify", {"labels": labels})
        if errors:
            raise ValueError(f"{name} data is invalid:\n" + "\n".join(errors))
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "test.jsonl", test)
    print(f"labels: {len(labels)}, train: {len(train)}, test: {len(test)}")
