import argparse
import json
import time

import torch
from datasets import Dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from tenanttune import config
from tenanttune.data.format import load_jsonl
from tenanttune.registry import Registry
from tenanttune.training.dataset import to_prompt_completion


def load_model(quantize_4bit: bool):
    if not quantize_4bit:
        return AutoModelForCausalLM.from_pretrained(config.BASE_MODEL, dtype=torch.float16)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        config.BASE_MODEL, quantization_config=quantization, dtype=torch.float16
    )
    return prepare_model_for_kbit_training(model)


def train(
    tenant_id: str,
    quantize_4bit: bool = True,
    epochs: int = 2,
    max_train: int | None = None,
    out_name: str | None = None,
) -> dict:
    registry = Registry(config.registry_path())
    tenant = registry.get(tenant_id)
    if tenant is None:
        raise ValueError(f"unknown tenant {tenant_id!r}")
    rows = load_jsonl(config.data_dir(tenant_id) / "train.jsonl")[:max_train]
    output_dir = config.adapter_dir(out_name or tenant_id)

    trainer = SFTTrainer(
        model=load_model(quantize_4bit),
        args=SFTConfig(
            output_dir=str(output_dir),
            learning_rate=2e-4,
            num_train_epochs=epochs,
            per_device_train_batch_size=8,
            gradient_accumulation_steps=2,
            max_length=config.MAX_SEQ_LEN,
            fp16=True,
            logging_steps=20,
            save_strategy="no",
            completion_only_loss=True,
            seed=config.SEED,
        ),
        train_dataset=Dataset.from_list(to_prompt_completion(rows, tenant)),
        peft_config=LoraConfig(
            r=config.LORA_R,
            lora_alpha=config.LORA_ALPHA,
            lora_dropout=config.LORA_DROPOUT,
            target_modules=config.LORA_TARGETS,
            task_type="CAUSAL_LM",
        ),
    )
    for param in trainer.model.parameters():
        if param.requires_grad:
            param.data = param.data.float()

    start = time.perf_counter()
    trainer.train()
    train_seconds = time.perf_counter() - start
    trainable_params, total_params = trainer.model.get_nb_trainable_parameters()
    stats = {
        "tenant_id": tenant_id,
        "quantized": quantize_4bit,
        "n_train": len(rows),
        "epochs": epochs,
        "train_seconds": round(train_seconds, 1),
        "peak_gpu_mb": torch.cuda.max_memory_allocated() // 2**20,
        "trainable_params": trainable_params,
        "total_params": total_params,
    }

    trainer.model.save_pretrained(output_dir)
    (output_dir / "train_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    if not out_name:
        registry.set_adapter(tenant_id, str(output_dir))
        registry.set_status(tenant_id, "trained")
        registry.update_metrics(tenant_id, {"training": stats})
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tenant", required=True)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-train", type=int)
    parser.add_argument("--out-name")
    args = parser.parse_args()
    stats = train(args.tenant, not args.no_4bit, args.epochs, args.max_train, args.out_name)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
