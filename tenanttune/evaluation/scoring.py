import json
import math

QUOTES = " \t\r\n\"'`"


def normalize_label(s: str) -> str:
    label = s.lower().lstrip(QUOTES).rstrip(QUOTES + ".")
    return label.replace(" ", "_").replace("-", "_")


def extract_json(text: str) -> dict | None:
    start, end = text.find("{"), text.rfind("}")
    try:
        obj = json.loads(text[start : end + 1])
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def normalize_value(v) -> object:
    if v is None or isinstance(v, (bool, list, dict)):
        return v
    try:
        number = float(v)
    except (ValueError, OverflowError):
        number = math.nan
    return number if math.isfinite(number) else str(v).strip().lower()


def _check_lengths(preds, golds) -> None:
    if len(preds) != len(golds):
        raise ValueError(f"got {len(preds)} predictions for {len(golds)} gold answers")
    if not golds:
        raise ValueError("there is nothing to score")


def score_classification(preds, golds) -> dict:
    _check_lengths(preds, golds)
    correct = sum(normalize_label(pred) == normalize_label(gold) for pred, gold in zip(preds, golds))
    return {"accuracy": correct / len(golds), "n": len(golds)}


def score_json(preds, golds, fields) -> dict:
    _check_lengths(preds, golds)
    n = len(golds)
    valid = 0
    exact = 0
    correct = {field: 0 for field in fields}
    for pred, gold in zip(preds, golds):
        answer = extract_json(pred)
        if answer is None:
            continue
        valid += 1
        expected = json.loads(gold)
        matches = {f: normalize_value(answer.get(f)) == normalize_value(expected.get(f)) for f in fields}
        exact += all(matches.values())
        for field, match in matches.items():
            correct[field] += match
    return {
        "valid_json_rate": valid / n,
        "exact_match": exact / n,
        "field_accuracy": {field: count / n for field, count in correct.items()},
        "n": n,
    }


def score(task_type: str, task_config: dict, preds, golds) -> dict:
    if task_type == "classify":
        result = score_classification(preds, golds)
        return {**result, "primary": result["accuracy"]}
    if task_type == "json_extract":
        result = score_json(preds, golds, task_config["fields"])
        return {**result, "primary": result["exact_match"]}
    raise ValueError(f"invalid task_type {task_type!r}")
