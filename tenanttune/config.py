import os
import re
from pathlib import Path

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

MAX_SEQ_LEN = 1024
MAX_INPUT_CHARS = 4000
MAX_NEW_TOKENS = 128
SEED = 42


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def home() -> Path:
    return _ensure_dir(Path(os.environ.get("TENANTTUNE_HOME", "./workspace")))


def validate_tenant_id(tenant_id: str) -> str:
    if not re.fullmatch(r"[a-z0-9_]{3,32}", tenant_id):
        raise ValueError(f"invalid tenant_id {tenant_id!r}: use 3-32 characters from a-z, 0-9, _")
    return tenant_id


def data_dir(tenant_id: str) -> Path:
    return _ensure_dir(home() / "data" / validate_tenant_id(tenant_id))


def adapter_dir(tenant_id: str) -> Path:
    return _ensure_dir(home() / "adapters" / validate_tenant_id(tenant_id))


def registry_path() -> Path:
    return home() / "registry.db"


def results_dir() -> Path:
    return _ensure_dir(home() / "results")
