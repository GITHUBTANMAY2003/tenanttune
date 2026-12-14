import argparse
from pathlib import Path

import pandas as pd

from tenanttune.data.format import save_dataset

BASE_URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data"


def convert_bank(rows: list[dict]) -> list[dict]:
    return [{"input": row["text"].strip(), "output": row["category"]} for row in rows]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train = pd.read_csv(f"{BASE_URL}/train.csv", keep_default_na=False).to_dict("records")
    test = pd.read_csv(f"{BASE_URL}/test.csv", keep_default_na=False).to_dict("records")
    save_dataset(args.out, convert_bank(train), convert_bank(test))


if __name__ == "__main__":
    main()
