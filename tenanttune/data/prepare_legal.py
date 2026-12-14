import argparse
from collections import Counter
from pathlib import Path

from datasets import load_dataset

from tenanttune.data.format import save_dataset


def convert_ledgar(
    rows: list[dict], label_names: list[str], top_k: int = 10, max_chars: int = 1500
) -> tuple[list[dict], list[str]]:
    counts = Counter(label_names[row["label"]] for row in rows)
    kept = sorted(sorted(counts, key=lambda name: (-counts[name], name))[:top_k])
    converted = [
        {"input": row["text"][:max_chars], "output": label_names[row["label"]]}
        for row in rows
        if label_names[row["label"]] in kept
    ]
    return converted, kept


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    dataset = load_dataset("coastalcph/lex_glue", "ledgar")
    label_names = dataset["train"].features["label"].names
    train, kept = convert_ledgar(list(dataset["train"]), label_names)
    all_test, _ = convert_ledgar(list(dataset["test"]), label_names, top_k=len(label_names))
    test = [row for row in all_test if row["output"] in kept]
    save_dataset(args.out, train, test)


if __name__ == "__main__":
    main()
