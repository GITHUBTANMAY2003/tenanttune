import os
import re
from pathlib import Path

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

MAX_SEQ_LEN = 1024      # tokens
MAX_INPUT_CHARS = 4000  # raw input text, capped at the gateway
MAX_NEW_TOKENS = 128
SEED = 42


# Creates a folder if it is missing and returns it.
# Needed so the path functions below don't each repeat the mkdir call.
def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


# Returns the workspace root, from TENANTTUNE_HOME or ./workspace by default.
# Needed so the same code works on the Mac, on Colab (Drive) and in tests.
def home() -> Path:
    return _ensure_dir(Path(os.environ.get("TENANTTUNE_HOME", "./workspace")))


# Returns the tenant id unchanged if it is valid, otherwise raises ValueError.
# Needed because ids become folder names, so "../x" must never reach a path.
def validate_tenant_id(tenant_id: str) -> str:
    # fullmatch, because "$" in re.match would also accept a trailing newline.
    if not re.fullmatch(r"[a-z0-9_]{3,32}", tenant_id):
        raise ValueError(f"invalid tenant_id {tenant_id!r}: use 3-32 characters from a-z, 0-9, _")
    return tenant_id


# Returns the folder holding one tenant's dataset.
# Needed so every script looks for a tenant's data in the same place.
def data_dir(tenant_id: str) -> Path:
    return _ensure_dir(home() / "data" / validate_tenant_id(tenant_id))


# Returns the folder holding one tenant's trained LoRA adapter.
# Needed so training writes the adapter exactly where serving looks for it.
def adapter_dir(tenant_id: str) -> Path:
    return _ensure_dir(home() / "adapters" / validate_tenant_id(tenant_id))


# Returns the path of the SQLite tenant registry (the file itself is not created).
# Needed so onboarding, training and the gateway share one registry.
def registry_path() -> Path:
    return home() / "registry.db"


# Returns the folder for evaluation and benchmark results.
# Needed so all reported numbers are saved in one place.
def results_dir() -> Path:
    return _ensure_dir(home() / "results")
