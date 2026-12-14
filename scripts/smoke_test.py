import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tenanttune import config

EXAMPLES = [
    {
        "instruction": "Classify this bank customer message into a short intent label. Reply with only the label.",
        "input": "I ordered my new card two weeks ago and it still has not arrived.",
    },
    {
        "instruction": "Convert this shopping search query into JSON filters. Reply with only the JSON.",
        "input": "sasta red kurta under 1000",
    },
    {
        "instruction": "Name the type of this contract clause. Reply with only the clause type.",
        "input": "This Agreement shall be governed by and construed in accordance with the laws of the State of New York.",
    },
]


def generate(model, tokenizer, instruction, text):
    messages = [{"role": "user", "content": f"{instruction}\n\n{text}"}]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to("cuda")
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=config.MAX_NEW_TOKENS, do_sample=False)
    prompt_length = inputs["input_ids"].shape[1]
    return tokenizer.decode(output[0][prompt_length:], skip_special_tokens=True).strip()


def main():
    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(config.BASE_MODEL, dtype=torch.float16).to("cuda")

    results = []
    for example in EXAMPLES:
        output = generate(model, tokenizer, example["instruction"], example["input"])
        results.append({**example, "output": output})
        print(f"Input:  {example['input']}\nOutput: {output}\n")

    path = config.results_dir() / "phase0_baseline.json"
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved to {path}")


if __name__ == "__main__":
    main()
