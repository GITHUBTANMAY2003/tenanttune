import json
from pathlib import Path

from tenanttune import config
from tenanttune.registry import Registry

QLORA_RUN = "bank_01"
LORA_RUN = "bank_01_lora16"


def eval_path(name: str) -> Path:
    return config.results_dir() / f"eval_{name}.json"


def load_run(name: str) -> list[str]:
    scores = json.loads(eval_path(name).read_text(encoding="utf-8"))
    stats = json.loads((config.adapter_dir(name) / "train_stats.json").read_text(encoding="utf-8"))
    return [
        f"{scores['base']['primary']:.3f}",
        f"{scores['adapter']['primary']:.3f}",
        f"{stats['train_seconds'] / 60:.1f} min",
        str(stats["peak_gpu_mb"]),
    ]


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def build_report(registry: Registry) -> str:
    columns = ["base primary", "adapter primary", "training time", "peak GPU MB"]
    rows = [[t.tenant_id, t.task_type, *load_run(t.tenant_id)] for t in registry.list() if eval_path(t.tenant_id).exists()]
    report = "# Results\n\n" + table(["tenant", "task", *columns], rows) + "\n"
    if eval_path(LORA_RUN).exists():
        runs = [["QLoRA (4-bit)", *load_run(QLORA_RUN)], ["LoRA (16-bit)", *load_run(LORA_RUN)]]
        report += f"\n## LoRA vs QLoRA ({QLORA_RUN})\n\n" + table(["method", *columns], runs) + "\n"
    return report


def main():
    path = config.results_dir() / "summary.md"
    path.write_text(build_report(Registry(config.registry_path())), encoding="utf-8")
    print(f"saved to {path}")


if __name__ == "__main__":
    main()
