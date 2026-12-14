def build_messages(task_type: str, task_config: dict, text: str) -> list[dict]:
    if task_type == "classify":
        labels = task_config["labels"]
        system = "Classify the user's text into exactly one of these labels:\n" + ", ".join(labels) + "\nReply with the label only."
    elif task_type == "json_extract":
        fields = task_config["fields"]
        system = "Extract these fields from the user's text: " + ", ".join(fields) + ". Reply with only a JSON object with exactly these keys. Use null for any field that is not mentioned."
    else:
        raise ValueError(f"invalid task_type {task_type!r}")
    if task_config.get("instructions"):
        system += "\n" + task_config["instructions"]
    return [{"role": "system", "content": system}, {"role": "user", "content": text}]
