# TenantTune Implementation Plan

**Goal:** A multi-tenant fine-tuning platform: one frozen Qwen2.5-1.5B-Instruct, one QLoRA-trained LoRA adapter per company, every company served from one T4 GPU with its own adapter, plus exact accuracy numbers and a 3 → 50 tenant scaling benchmark.

**Architecture:** A training plane (onboard → data → QLoRA training → evaluation) writes adapters and tenant records to shared storage (a workspace folder synced with a private Hugging Face dataset repo). A serving plane (FastAPI gateway → vLLM multi-LoRA) reads them: the gateway maps an API key to a tenant and asks vLLM to run the base model with that tenant's adapter. Nothing in the code is specific to the three demo companies; a company is a registry row + a dataset + an adapter.

**Tech Stack:** Python ≥ 3.10, SQLite, Hugging Face `transformers` + `peft` + `trl` + `bitsandbytes` (training), `vllm` (evaluation and serving), FastAPI + httpx (gateway), Gradio (demo), pytest.

**Spec:** the "Design summary" section below (agreed in chat, 13 Dec 2026). Diagrams are made per phase only when asked for, because the design may change as we build.

---

## Design summary

- **Why:** companies want models tuned on their own private data without paying for one full model per company. LoRA makes each company's fine-tune a small adapter; QLoRA makes training it cheap (4-bit base, fits a free T4); vLLM serves many adapters from one base model.
- **Demo tenants (the system is built for N, these are just the first three):**

| tenant_id | Company | Task type | Data | Primary metric |
|---|---|---|---|---|
| `bank_01` | SafeBank | `classify` — message → intent label (77 labels) | Banking77 (PolyAI GitHub CSVs) | accuracy |
| `shop_02` | TrendKart | `json_extract` — Hinglish search query → JSON filters | our own template generator | exact match (+ per-field accuracy) |
| `legal_03` | LexFirm | `classify` — contract clause → clause type (top 10) | LEDGAR (`coastalcph/lex_glue`, config `ledgar`) | accuracy |

- **Non-goals:** multiple GPUs, billing, user accounts, dashboards, auto-retraining, LLM-as-judge, external LLM APIs. README explains how these would work.
- **Anti-goals:** code Tanmay can't explain, numbers that can't be reproduced, a demo that only works on a lucky run.
- **Where things run:** Mac = write code + unit tests (no GPU libraries). Public GitHub repo = the code (Mac pushes, Kaggle clones/pulls). Kaggle T4 = every real run (data prep, onboarding, training, eval, serving, benchmark, demo). Private Hugging Face dataset repo `Tanmay010/tenanttune-workspace` = workspace only: data, adapters, registry, results; `scripts/sync_workspace.py` pulls it at the start of a Kaggle session and pushes it after runs. Workspace files never go into git.

## Global Constraints

- Base model: `Qwen/Qwen2.5-1.5B-Instruct`. Its weights are never modified or merged.
- LoRA: `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]`.
- QLoRA: 4-bit NF4, double quantization, compute dtype `float16` (T4 has no bfloat16).
- Serving and evaluation dtype: `float16`. Generation: temperature `0`, `max_tokens=128`.
- `MAX_SEQ_LEN = 1024` tokens; raw input text capped at `4000` characters at the gateway; LEDGAR clauses truncated to `1500` characters during data prep.
- Workspace root comes from env var `TENANTTUNE_HOME` (default `./workspace`). On Kaggle: `/kaggle/working/workspace`, synced with the private Hugging Face dataset repo named in `TENANTTUNE_WORKSPACE_REPO` (`Tanmay010/tenanttune-workspace`).
- Code reaches Kaggle only through the public GitHub repo `GITHUBTANMAY2003/tenanttune`, cloned to `/kaggle/working/tenanttune`. `HF_TOKEN` lives in Kaggle Secrets and is never printed or committed.
- Kaggle installs come from `requirements-gpu.lock` and `requirements.txt`.
- Only Kaggle writes to the real `registry.db`. Mac tests always use temporary directories.
- `tenant_id` must match `^[a-z0-9_]{3,32}$` everywhere it is accepted (it is used in file paths).
- The adapter used for a request is chosen by the server from the API key, never by the client.
- API keys: format `tt_` + `secrets.token_urlsafe(24)`; only the SHA-256 hash is stored.
- Random seed `42` for every split and sample unless a task says otherwise.
- No external LLM API calls anywhere in the project.
- `pytest -q` on the Mac must pass with only `requirements.txt` installed.
- Commits are Tanmay's own: no co-author trailers.

## Review Focus

1. **Path-like tenant ids** (`../x`, `Bank_01`, `a`): must be rejected before any file path is built → test in Task 0.1 (`test_validate_tenant_id_rejects_bad_ids`).
2. **Client tries to pick another tenant** by sending `tenant_id` or `model` in the request body: request must be rejected (422), never routed → test in Task 4.1 (`test_extra_fields_rejected`).
3. **Model output for JSON tasks wrapped in ```json fences or with text around it**: scorer extracts the object; truly invalid output counts as wrong, never crashes → tests in Task 3.1 (`test_extract_json_handles_fences`, `test_score_json_invalid_counts_wrong`).
4. **Tenant exists but is not `ready`** (never trained, or adapter did not beat base): gateway returns 503 with a clear message instead of a vLLM 404 → test in Task 4.1 (`test_not_ready_tenant_503`).
5. **Label written slightly differently** (`"Card Arrival."`, `" card_arrival "`): counts as correct; a label that isn't in the list counts as wrong → test in Task 3.1 (`test_normalize_label_variants`).

---

## File structure

```
tenanttune/                      # repo root (on the Mac)
├── requirements.txt             # Mac + tests: fastapi, uvicorn, httpx, pydantic, datasets, pandas, matplotlib, pytest
├── requirements-gpu.lock        # Kaggle extras, exact versions: vllm, peft, trl, bitsandbytes, accelerate, gradio
├── Makefile                     # `make test`
├── notebooks/kaggle_runner.ipynb # one section per phase; cells only call scripts/modules
├── scripts/
│   ├── sync_workspace.py        # pull / push the workspace repo
│   ├── start_vllm.sh            # Phase 4
│   ├── start_gateway.sh         # Phase 4
│   └── serve_check.py           # Phase 4
├── tenanttune/
│   ├── config.py                # paths, constants, tenant_id validation
│   ├── registry.py              # SQLite tenant registry
│   ├── templates.py             # task type → chat messages (shared by training AND serving)
│   ├── onboard.py               # CLI: validate data, register tenant, issue API key
│   ├── data/
│   │   ├── format.py            # JSONL read/write, validation, split
│   │   ├── prepare_bank.py      # Banking77 → standard format
│   │   ├── prepare_legal.py     # LEDGAR → standard format
│   │   └── shop_generator.py    # Hinglish query → JSON filter examples
│   ├── training/
│   │   ├── dataset.py           # standard rows → TRL prompt/completion rows
│   │   └── train.py             # QLoRA / LoRA training CLI (GPU)
│   ├── evaluation/
│   │   ├── scoring.py           # exact-match + JSON field scoring
│   │   ├── evaluate.py          # base vs adapter on test set with vLLM (GPU)
│   │   └── report.py            # results/summary.md
│   ├── gateway/
│   │   ├── backend.py           # Backend protocol, FakeBackend, VLLMBackend
│   │   └── app.py               # FastAPI app factory
│   ├── bench/
│   │   ├── tenants.py           # make / remove benchmark tenants
│   │   └── load_test.py         # traffic generator + metrics + chart
│   └── demo/app.py              # Gradio side-by-side demo
└── tests/                       # unit tests, CPU only
```

The GPU scripts (`train.py`, `evaluate.py`, `report.py`) and the Kaggle-only scripts (`sync_workspace.py`, `serve_check.py`) have no unit tests; they are verified by real runs on Kaggle.

---

# Phase 0 — Setup

**You should be able to explain after this phase:** why training happens on Kaggle and not the Mac (8 GB unified memory), why a private Hugging Face repo is the shared storage.

### Task 0.1: Project skeleton and config

**Files:**
- Create: `requirements.txt`, `Makefile`, `.gitignore`, `tenanttune/__init__.py`, `tenanttune/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces (`tenanttune/config.py`):
  - constants `BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"`, `LORA_R = 16`, `LORA_ALPHA = 32`, `LORA_DROPOUT = 0.05`, `LORA_TARGETS` (list from Global Constraints), `MAX_SEQ_LEN = 1024`, `MAX_INPUT_CHARS = 4000`, `MAX_NEW_TOKENS = 128`, `SEED = 42`
  - `home() -> Path` (reads `TENANTTUNE_HOME`, creates it if missing)
  - `validate_tenant_id(tenant_id: str) -> str` (returns it, or raises `ValueError`)
  - `data_dir(tenant_id) -> Path` = `home()/data/<id>`; `adapter_dir(tenant_id) -> Path` = `home()/adapters/<id>`; `registry_path() -> Path` = `home()/registry.db`; `results_dir() -> Path` = `home()/results` — all call `validate_tenant_id` where an id is passed and create the directory.

- [x] **Step 1: Write the failing tests**

```python
def test_home_uses_env(tmp_path, monkeypatch):
    monkeypatch.setenv("TENANTTUNE_HOME", str(tmp_path / "ws"))
    assert config.home() == tmp_path / "ws" and (tmp_path / "ws").is_dir()

def test_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("TENANTTUNE_HOME", str(tmp_path))
    assert config.data_dir("bank_01") == tmp_path / "data" / "bank_01"
    assert config.adapter_dir("bank_01") == tmp_path / "adapters" / "bank_01"
    assert config.registry_path() == tmp_path / "registry.db"

@pytest.mark.parametrize("bad", ["../x", "Bank_01", "a", "x" * 33, "bank-01", ""])
def test_validate_tenant_id_rejects_bad_ids(bad):
    with pytest.raises(ValueError):
        config.validate_tenant_id(bad)
```

- [x] **Step 2: Run** `pytest tests/test_config.py -v` → FAIL (module not found)
- [x] **Step 3: Implement `tenanttune/config.py`** per the Interfaces block. `Makefile`: `test: pytest -q`. `.gitignore`: `workspace/`, `__pycache__/`, `.venv/`, `.pytest_cache/`.
- [x] **Step 4: Run** `pytest tests/test_config.py -v` → PASS
- [x] **Step 5: Commit** `git commit -m "project skeleton and config"`

### Task 0.2: Kaggle runner and workspace sync

**Files:**
- Create: `notebooks/kaggle_runner.ipynb`, `scripts/sync_workspace.py`, `requirements-gpu.lock`

**Interfaces:**
- Consumes: `config.home()`, env vars `TENANTTUNE_WORKSPACE_REPO` and `HF_TOKEN`
- Produces: notebook "Setup" section reused by every later phase; `python scripts/sync_workspace.py {pull,push}`, which syncs the whole `TENANTTUNE_HOME` folder with the private Hugging Face dataset repo

- [x] **Step 1: Pin GPU versions** — `requirements-gpu.lock` holds the exact versions of torch, transformers, peft, trl, bitsandbytes, accelerate, vllm, datasets and gradio.
- [x] **Step 2: Write `scripts/sync_workspace.py`** — `pull` downloads the repo into `TENANTTUNE_HOME` and succeeds when the repo is still empty; `push` uploads the folder. The token is never printed. `pull` overwrites local files with the repo's version, so push after every run that changes the workspace; `push` does not delete files from the repo.
- [x] **Step 3: Notebook "Setup" section** — cells, in order: `git clone https://github.com/GITHUBTANMAY2003/tenanttune.git /kaggle/working/tenanttune` (or `git pull` if it already exists); `%cd /kaggle/working/tenanttune`; `%env TENANTTUNE_HOME=/kaggle/working/workspace`, `%env TENANTTUNE_WORKSPACE_REPO=Tanmay010/tenanttune-workspace` and `%env CUDA_VISIBLE_DEVICES=0` (Kaggle's T4 option has two GPUs, we use one); read `HF_TOKEN` from Kaggle Secrets into the environment; `pip install -q -r requirements-gpu.lock -r requirements.txt`; print `torch.cuda.get_device_name(0)`; `python scripts/sync_workspace.py pull`. The "Save workspace" section after Phase 2 runs `python scripts/sync_workspace.py push`; Phases 3 and 5 end with their own push cell.
- [x] **Step 4: On the Mac** commit and `git push`; **on Kaggle** import the notebook, turn on the T4 GPU and Internet, add the `HF_TOKEN` secret, run the Setup section
  Expected: device name contains `T4`; the pull finishes without an error, also when the repo is empty.
- [x] **Step 5: Commit** `git commit -m "kaggle runner and workspace sync"`

---

# Phase 1 — Tenants & data

**You should be able to explain:** what a tenant is in this system, why onboarding is data-driven (no code per company), why one standard data format, why API keys are stored hashed, why the same prompt template must be used in training and serving.

### Task 1.1: Tenant registry

**Files:**
- Create: `tenanttune/registry.py`
- Test: `tests/test_registry.py`

**Interfaces:**
- Consumes: `config.validate_tenant_id`
- Produces:
  - `@dataclass Tenant`: `tenant_id: str, name: str, task_type: str, task_config: dict, status: str, adapter_path: str | None, metrics: dict`
  - `STATUSES = ("registered", "trained", "ready")`; allowed transitions: registered→trained, trained→trained, trained→ready, ready→trained
  - `class Registry(db_path: Path)`: `add_tenant(tenant_id, name, task_type, task_config) -> str` (returns plaintext key once), `get(tenant_id) -> Tenant | None`, `get_by_api_key(api_key) -> Tenant | None`, `list(status: str | None = None) -> list[Tenant]`, `set_status(tenant_id, status) -> None`, `set_adapter(tenant_id, path: str) -> None`, `update_metrics(tenant_id, new: dict) -> None` (merges keys), `delete(tenant_id) -> None`
  - `task_type` ∈ `{"classify", "json_extract"}`; `task_config` stored as JSON text

- [x] **Step 1: Write the failing tests**

```python
def test_add_and_get(reg):
    key = reg.add_tenant("bank_01", "SafeBank", "classify", {"labels": ["a", "b"]})
    assert key.startswith("tt_")
    t = reg.get("bank_01")
    assert t.status == "registered" and t.task_config == {"labels": ["a", "b"]}

def test_key_lookup_and_hash_only(reg, db_path):
    key = reg.add_tenant("bank_01", "SafeBank", "classify", {"labels": ["a"]})
    assert reg.get_by_api_key(key).tenant_id == "bank_01"
    assert reg.get_by_api_key("tt_wrong") is None
    assert key.encode() not in db_path.read_bytes()

def test_duplicate_id_rejected(reg): ...          # second add_tenant("bank_01", ...) raises ValueError
def test_bad_task_type_rejected(reg): ...         # task_type "chat" raises ValueError
def test_status_transitions(reg): ...             # registered→ready raises ValueError; registered→trained→ready works; ready→trained works
def test_update_metrics_merges(reg): ...          # {"a":1} then {"b":2} → {"a":1,"b":2}
def test_list_filter_and_delete(reg): ...         # list("ready") filters; delete removes; get → None
```

- [x] **Step 2: Run** `pytest tests/test_registry.py -v` → FAIL
- [x] **Step 3: Implement `Registry`** with the standard-library `sqlite3`; one table `tenants`; hash = `hashlib.sha256(key.encode()).hexdigest()` in an indexed column.
- [x] **Step 4: Run** → PASS
- [x] **Step 5: Commit** `git commit -m "tenant registry"`

### Task 1.2: Standard data format and prompt templates

**Files:**
- Create: `tenanttune/data/__init__.py`, `tenanttune/data/format.py`, `tenanttune/templates.py`
- Test: `tests/test_format.py`, `tests/test_templates.py`

**Interfaces:**
- Produces (`format.py`): a row is `{"input": str, "output": str}`; for `json_extract` the output is `json.dumps(obj, sort_keys=True, ensure_ascii=False)`.
  - `load_jsonl(path) -> list[dict]`, `write_jsonl(path, rows) -> None`
  - `validate_examples(rows, task_type, task_config) -> list[str]` — returns human-readable errors (empty list = valid)
  - `split(rows, test_size: int, seed: int = 42) -> tuple[list, list]`
- Produces (`templates.py`): `build_messages(task_type: str, task_config: dict, text: str) -> list[dict]` returning `[{"role":"system",...},{"role":"user","content":text}]`. System text is exactly:
  - classify: `"Classify the user's text into exactly one of these labels:\n" + ", ".join(labels) + "\nReply with the label only."`
  - json_extract: `"Extract these fields from the user's text: " + ", ".join(fields) + ". Reply with only a JSON object with exactly these keys. Use null for any field that is not mentioned."`
  - if `task_config` has `"instructions"`, append `"\n" + instructions` to the system text.

- [x] **Step 1: Write the failing tests**

```python
def test_validate_catches_problems():
    rows = [{"input": "", "output": "a"}, {"input": "x", "output": "zzz"}, {"input": "y"}]
    errs = validate_examples(rows, "classify", {"labels": ["a", "b"]})
    assert len(errs) == 3            # empty input, unknown label, missing output

def test_validate_json_rows():
    good = {"input": "q", "output": json.dumps({"colour": "red", "price_max": None}, sort_keys=True)}
    bad = {"input": "q", "output": "{not json"}
    extra = {"input": "q", "output": json.dumps({"colour": "red", "size": "M"})}
    cfg = {"fields": ["colour", "price_max"]}
    assert validate_examples([good], "json_extract", cfg) == []
    assert len(validate_examples([bad, extra], "json_extract", cfg)) == 2

def test_split_deterministic_and_disjoint(): ...   # same seed → same split; len(test) == test_size; no row in both
def test_jsonl_roundtrip_unicode(tmp_path): ...   # Hindi text survives write → load

def test_build_messages_classify():
    m = build_messages("classify", {"labels": ["a", "b"]}, "hello")
    assert m[0]["content"] == "Classify the user's text into exactly one of these labels:\na, b\nReply with the label only."
    assert m[1] == {"role": "user", "content": "hello"}

def test_build_messages_json_with_instructions(): ...  # fields listed in order; instructions appended after "\n"
```

- [x] **Step 2: Run** → FAIL
- [x] **Step 3: Implement both modules**
- [x] **Step 4: Run** → PASS
- [x] **Step 5: Commit** `git commit -m "standard data format and prompt templates"`

### Task 1.3: Bank and legal data preparation

**Files:**
- Create: `tenanttune/data/prepare_bank.py`, `tenanttune/data/prepare_legal.py`
- Test: `tests/test_prepare.py`

**Interfaces:**
- Consumes: `format.write_jsonl`, `format.validate_examples`, `config.SEED`
- Produces:
  - `convert_bank(rows: list[dict]) -> list[dict]` — input rows have keys `text`, `category`; output rows `{"input": text.strip(), "output": category}`
  - `convert_ledgar(rows: list[dict], label_names: list[str], top_k: int = 10, max_chars: int = 1500) -> tuple[list[dict], list[str]]` — input rows have `text`, `label` (int); keeps only the `top_k` most frequent labels (ties broken by name), truncates text to `max_chars`, returns rows + the kept label names (sorted)
  - CLIs: `python -m tenanttune.data.prepare_bank --out <dir>` and `python -m tenanttune.data.prepare_legal --out <dir>` write `train.jsonl` (3000 rows, stratified so every label appears) and `test.jsonl` (500 rows), sampled with seed 42 from the official train and test splits respectively, and print label count + row counts
  - Sources: Banking77 CSVs `https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv` and `.../test.csv` (columns `text`, `category`; the Hugging Face copy is script-based and no longer loads); LEDGAR via `datasets.load_dataset("coastalcph/lex_glue", "ledgar")`

- [x] **Step 1: Write the failing tests** (pure functions, tiny fake rows, no downloads)

```python
def test_convert_bank():
    out = convert_bank([{"text": " my card hasn't arrived ", "category": "card_arrival"}])
    assert out == [{"input": "my card hasn't arrived", "output": "card_arrival"}]

def test_convert_ledgar_top_k_and_truncate():
    names = ["Governing Laws", "Notices", "Waivers"]
    rows = [{"text": "x" * 2000, "label": 0}] * 3 + [{"text": "y", "label": 1}] * 2 + [{"text": "z", "label": 2}]
    out, kept = convert_ledgar(rows, names, top_k=2, max_chars=1500)
    assert kept == ["Governing Laws", "Notices"]
    assert len(out) == 5 and max(len(r["input"]) for r in out) == 1500
```

- [x] **Step 2: Run** → FAIL
- [x] **Step 3: Implement** both modules (downloads only inside `main()`).
- [x] **Step 4: Run** → PASS; then on Kaggle: `!python -m tenanttune.data.prepare_bank --out /kaggle/working/workspace/raw/bank_01` and `...prepare_legal --out /kaggle/working/workspace/raw/legal_03`
  Expected: bank prints `labels: 77, train: 3000, test: 500`; legal prints `labels: 10, train: 3000, test: 500` (if a top-10 class has too few test rows, the script prints the real test count — record it, do not pad).
- [x] **Step 5: Commit** `git commit -m "bank and legal data preparation"`

### Task 1.4: Hinglish shop query generator

**Files:**
- Create: `tenanttune/data/shop_generator.py`
- Test: `tests/test_shop_generator.py`

**Interfaces:**
- Produces:
  - `FIELDS = ["brand", "category", "colour", "gender", "occasion", "price_max", "price_min"]` (sorted, matches the JSON key order)
  - `HINGLISH_WORDS` — list of words like `sasta`, `wala`, `ke liye`, `chahiye`, `mein`, `ka`, `accha`
  - `generate(n: int, seed: int) -> list[dict]` — standard rows; every output has all 7 keys, absent fields `null`, prices are `int`
  - CLI `python -m tenanttune.data.shop_generator --out <dir>` → `train.jsonl` = `generate(3000, seed=1)`, `test.jsonl` = `generate(600, seed=2)` with any input already in train removed, then first 500 kept
- Vocabulary and templates are the implementer's call (aim for ≥ 15 categories, ≥ 10 colours, ≥ 8 brands, ≥ 6 occasions, ≥ 20 sentence templates, typos in ~10% of queries).

- [x] **Step 1: Write the failing tests**

```python
def test_deterministic(): assert generate(50, seed=1) == generate(50, seed=1)
def test_outputs_valid():
    for r in generate(300, seed=3):
        obj = json.loads(r["output"])
        assert sorted(obj) == FIELDS
        if obj["price_min"] is not None and obj["price_max"] is not None:
            assert obj["price_min"] <= obj["price_max"]
def test_hinglish_share():
    rows = generate(500, seed=4)
    share = sum(any(w in r["input"].lower() for w in HINGLISH_WORDS) for r in rows) / len(rows)
    assert share >= 0.3
def test_passes_validation():
    assert validate_examples(generate(100, seed=5), "json_extract", {"fields": FIELDS}) == []
```

- [x] **Step 2: Run** → FAIL
- [x] **Step 3: Implement**
- [x] **Step 4: Run** → PASS; on Kaggle `!python -m tenanttune.data.shop_generator --out /kaggle/working/workspace/raw/shop_02` → prints `train: 3000, test: 500`
- [x] **Step 5: Commit** `git commit -m "hinglish shop query generator"`

### Task 1.5: Onboarding CLI

**Files:**
- Create: `tenanttune/onboard.py`
- Test: `tests/test_onboard.py`

**Interfaces:**
- Consumes: `Registry`, `format.load_jsonl`, `format.validate_examples`, `config.data_dir`
- Produces:
  - `onboard(registry: Registry, tenant_id: str, name: str, task_type: str, source_dir: Path, fields: list[str] | None = None, instructions: str | None = None) -> str` — reads `source_dir/train.jsonl` + `test.jsonl`; builds `task_config` (`classify`: `labels` = sorted unique train outputs; `json_extract`: `fields` required); validates both files; only if valid, copies them to `data_dir(tenant_id)` and registers; returns the API key. On any error: raises `ValueError` with all messages and leaves the registry and data dir untouched.
  - CLI: `python -m tenanttune.onboard --tenant-id ID --name NAME --task {classify,json_extract} --source DIR [--fields a,b] [--instructions TEXT] [--save-key FILE]`; `--save-key` merges `{tenant_id: key}` into a JSON file (used by the demo and benchmark).

- [x] **Step 1: Write the failing tests**

```python
def test_onboard_classify(reg, tmp_src):        # writes valid train/test into tmp_src
    key = onboard(reg, "bank_01", "SafeBank", "classify", tmp_src)
    t = reg.get("bank_01")
    assert t.status == "registered" and t.task_config["labels"] == ["a", "b"]
    assert (config.data_dir("bank_01") / "train.jsonl").exists() and key.startswith("tt_")

def test_onboard_invalid_is_atomic(reg, tmp_bad_src):
    with pytest.raises(ValueError):
        onboard(reg, "bank_01", "SafeBank", "classify", tmp_bad_src)
    assert reg.get("bank_01") is None and not (config.home() / "data" / "bank_01").exists()

def test_test_label_not_in_train_rejected(...): ...   # test.jsonl label unseen in train → ValueError
def test_json_extract_requires_fields(...): ...        # fields=None → ValueError
```

- [x] **Step 2: Run** → FAIL
- [x] **Step 3: Implement**
- [x] **Step 4: Run** → PASS; on Kaggle onboard all three:
  - `bank_01` / SafeBank / classify / `/kaggle/working/workspace/raw/bank_01`
  - `shop_02` / TrendKart / json_extract / `--fields` = `FIELDS` / `--instructions "The text is a shopping search query, possibly in Hinglish. Prices are in rupees."`
  - `legal_03` / LexFirm / classify / `/kaggle/working/workspace/raw/legal_03`
  - all with `--save-key $TENANTTUNE_HOME/demo_keys.json`
  Expected: three `registered` tenants when listing the registry.
- [x] **Step 5: Commit** `git commit -m "onboarding cli"`

---

# Phase 2 — QLoRA training

**You should be able to explain:** what is frozen and what is trained, what `r` and `alpha` do, why 4-bit loading saves memory and what NF4 is, why loss is computed only on the answer, why the training prompt must equal the serving prompt, what is inside the saved adapter folder.

### Task 2.1: Training dataset builder

**Files:**
- Create: `tenanttune/training/__init__.py`, `tenanttune/training/dataset.py`
- Test: `tests/test_training_dataset.py`

**Interfaces:**
- Consumes: `templates.build_messages`, `Tenant`
- Produces: `to_prompt_completion(rows: list[dict], tenant: Tenant) -> list[dict]`, each item `{"prompt": build_messages(...), "completion": [{"role": "assistant", "content": row["output"]}]}` (TRL conversational prompt–completion format, so loss is only on the completion).

- [x] **Step 1: Write the failing tests**

```python
def test_prompt_equals_serving_prompt(tenant):
    item = to_prompt_completion([{"input": "hi", "output": "a"}], tenant)[0]
    assert item["prompt"] == build_messages(tenant.task_type, tenant.task_config, "hi")
    assert item["completion"] == [{"role": "assistant", "content": "a"}]
```

- [x] **Step 2–4:** run → FAIL, implement, run → PASS
- [x] **Step 5: Commit** `git commit -m "training dataset builder"`

### Task 2.2: QLoRA training script

**Files:**
- Create: `tenanttune/training/train.py`

**Interfaces:**
- Consumes: `Registry`, `config.*` LoRA constants, `to_prompt_completion`, `format.load_jsonl`
- Produces:
  - `train(tenant_id: str, quantize_4bit: bool = True, epochs: int = 2, max_train: int | None = None, out_name: str | None = None) -> dict`
  - CLI: `python -m tenanttune.training.train --tenant ID [--no-4bit] [--epochs N] [--max-train N] [--out-name NAME]`
  - Saves the adapter to `adapter_dir(out_name or tenant_id)` and `train_stats.json` next to it: `{tenant_id, quantized, n_train, epochs, train_seconds, peak_gpu_mb, trainable_params, total_params}`
  - When `out_name` is unset: `registry.set_adapter`, `set_status("trained")`, `update_metrics({"training": stats})`. When set (experiments): registry untouched.
- Settings (exact): `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)` when quantizing, else load in float16; `prepare_model_for_kbit_training` only when quantizing; `LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=LORA_TARGETS, task_type="CAUSAL_LM")`; `SFTConfig(learning_rate=2e-4, num_train_epochs=epochs, per_device_train_batch_size=8, gradient_accumulation_steps=2, max_length=1024, fp16=True, logging_steps=20, save_strategy="no", completion_only_loss=True, seed=42)`. Peak memory = `torch.cuda.max_memory_allocated() // 2**20` after training.

- [x] **Step 1: Quick run on Kaggle** `!python -m tenanttune.training.train --tenant bank_01 --max-train 64 --epochs 1 --out-name smoke_bank`
  Expected: finishes in < 5 min; `adapters/smoke_bank/` contains `adapter_model.safetensors` (< 100 MB) and `adapter_config.json` with `"r": 16`; trainable params ≈ 1% of total.
- [x] **Step 2: Full runs** for `bank_01`, `shop_02`, `legal_03` (one Kaggle session each if needed; run "Save workspace" after each tenant so a disconnect only loses the current tenant).
  Expected: registry shows all three `trained` with training metrics.
- [ ] **Step 3: Delete** `adapters/smoke_bank/`
- [x] **Step 4: Commit** `git commit -m "qlora training script"`

### Task 2.3: LoRA vs QLoRA experiment

**Files:** none new (uses `train.py` flags)

- [x] **Step 1:** On Kaggle `!python -m tenanttune.training.train --tenant bank_01 --no-4bit --out-name bank_01_lora16`
  Expected: completes; `peak_gpu_mb` higher than the QLoRA run of `bank_01`.
- [x] **Step 2:** Keep both `train_stats.json` files; `report.py` (Task 3.2) reads them, and accuracy for both comes from Task 3.2.

---

# Phase 3 — Evaluation

**You should be able to explain:** why a held-out test set, why greedy decoding for evaluation, why exact match is enough here and when you'd need an LLM judge, what the base-vs-adapter gap proves, how the LoRA vs QLoRA numbers compare.

### Task 3.1: Scoring

**Files:**
- Create: `tenanttune/evaluation/__init__.py`, `tenanttune/evaluation/scoring.py`
- Test: `tests/test_scoring.py`

**Interfaces:**
- Produces:
  - `normalize_label(s: str) -> str` — strip; lowercase; remove surrounding quotes/backticks and trailing `.`; spaces and hyphens → `_`
  - `extract_json(text: str) -> dict | None` — strip ``` fences, take text from first `{` to last `}`, `json.loads`; `None` if that fails or isn't a dict
  - `normalize_value(v) -> object` — `None` stays `None`; numbers and numeric strings → `float`; other strings → stripped lowercase
  - `score_classification(preds, golds) -> {"accuracy": float, "n": int}`
  - `score_json(preds, golds, fields) -> {"valid_json_rate": float, "exact_match": float, "field_accuracy": {field: float}, "n": int}` — missing keys count as `None`; an invalid prediction counts as wrong on every field
  - `score(task_type, task_config, preds, golds) -> dict` — the above plus `"primary"` (accuracy or exact_match)
  - all raise `ValueError` if `len(preds) != len(golds)`

- [x] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("raw", ["Card Arrival.", " card_arrival ", "`card_arrival`", "card-arrival"])
def test_normalize_label_variants(raw): assert normalize_label(raw) == "card_arrival"

def test_unknown_label_is_wrong():
    assert score_classification(["lost_card", "xyz"], ["lost_card", "card_arrival"])["accuracy"] == 0.5

def test_extract_json_handles_fences():
    assert extract_json('```json\n{"colour": "red"}\n```') == {"colour": "red"}
    assert extract_json('Sure! {"colour": "red"} hope that helps') == {"colour": "red"}

def test_score_json_invalid_counts_wrong():
    gold = json.dumps({"colour": "red", "price_max": 1000})
    r = score_json(["not json", '{"colour": "Red", "price_max": "1000"}'], [gold, gold], ["colour", "price_max"])
    assert r["valid_json_rate"] == 0.5 and r["exact_match"] == 0.5 and r["field_accuracy"]["colour"] == 0.5

def test_length_mismatch_raises(): ...
```

- [x] **Step 2–4:** run → FAIL, implement, run → PASS
- [x] **Step 5: Commit** `git commit -m "scoring"`

### Task 3.2: Evaluation script and results report

**Files:**
- Create: `tenanttune/evaluation/evaluate.py`, `tenanttune/evaluation/report.py`

**Interfaces:**
- Consumes: `Registry`, `build_messages`, `score`, `config.*`
- Produces:
  - `evaluate(tenant_id: str, adapter_path: str | None = None, limit: int | None = None) -> dict` — uses `vllm.LLM(BASE_MODEL, dtype="float16", enable_lora=True, max_lora_rank=16, max_model_len=1024)` and `llm.chat(...)` with `SamplingParams(temperature=0, max_tokens=128)`, once without adapter (base) and once with `LoRARequest(tenant_id, 1, adapter_path or tenant.adapter_path)`
  - writes `results/eval_<tenant_id>.json` (or `eval_<adapter folder name>.json` when `adapter_path` is given): `{base: scores, adapter: scores, samples: first 20 of {input, gold, base_pred, adapter_pred}}`
  - when `adapter_path` is unset: `update_metrics({"eval": {"base": ..., "adapter": ...}})`; `set_status("ready")` only if `adapter.primary > base.primary`, otherwise print a warning and leave `trained`
  - CLI: `python -m tenanttune.evaluation.evaluate --tenant ID [--adapter-path P] [--limit N]`
  - `python -m tenanttune.evaluation.report` → `results/summary.md` table: tenant | task | base primary | adapter primary | training time | peak GPU MB, plus a LoRA vs QLoRA table when `eval_bank_01_lora16.json` exists

- [x] **Step 1:** On Kaggle `--tenant bank_01 --limit 20` → prints both scores, file written, nothing crashes
- [x] **Step 2:** Full runs for the three tenants, then `--tenant bank_01 --adapter-path $TENANTTUNE_HOME/adapters/bank_01_lora16`
  Expected: each adapter's primary metric clearly above base; all three tenants `ready`.
- [x] **Step 3:** `!python -m tenanttune.evaluation.report` → `results/summary.md` exists with 3 rows + the LoRA vs QLoRA table
- [x] **Step 4: Commit** `git commit -m "evaluation and results report"`

---

# Phase 4 — Multi-tenant serving

**You should be able to explain:** the request path from API key to adapter, why the server picks the adapter, what `max_loras` and `max_cpu_loras` control, what happens when a request arrives for an adapter that isn't on the GPU, how a new tenant goes live without a restart.

### Task 4.1: Gateway with a fake backend

**Files:**
- Create: `tenanttune/gateway/__init__.py`, `tenanttune/gateway/backend.py` (protocol + `FakeBackend` only), `tenanttune/gateway/app.py`
- Test: `tests/test_gateway.py`

**Interfaces:**
- Consumes: `Registry`, `build_messages`, `config.MAX_INPUT_CHARS`, `config.MAX_NEW_TOKENS`
- Produces:
  - `class Backend(Protocol)`: `async def generate(self, messages: list[dict], adapter: str | None, max_tokens: int) -> str`; `async def load_adapter(self, name: str, path: str) -> None`
  - `FakeBackend` — `generate` returns `f"{adapter}|{messages[-1]['content']}"`; `load_adapter` records names in `self.loaded`
  - `create_app(registry: Registry, backend: Backend, admin_token: str) -> FastAPI` with:
    - `POST /v1/predict` — header `Authorization: Bearer <key>`; body model `{"input": str}` with `extra="forbid"`, `min_length=1`, `max_length=MAX_INPUT_CHARS`; responses: `200 {"tenant_id", "output", "latency_ms"}`, `401` bad/missing key, `422` bad body, `503 {"detail": "tenant <id> is not ready (status: <status>)"}`, `503 {"detail": "tenant <id> is not loaded yet"}` when the tenant is `ready` but no `/admin/sync` has loaded its adapter yet (the backend is not called)
    - `POST /admin/sync` — header `X-Admin-Token`; calls `load_adapter(t.tenant_id, t.adapter_path)` for every `ready` tenant not loaded yet; returns `{"loaded": [ids]}`
    - `GET /health` → `{"status": "ok"}`
  - adapter name used with the backend = `tenant_id`

- [x] **Step 1: Write the failing tests** (FastAPI `TestClient`, temp registry, `FakeBackend`)

```python
def test_predict_routes_to_own_adapter(client, keys):
    sync(client)
    r = client.post("/v1/predict", json={"input": "hi"}, headers=auth(keys["bank_01"]))
    assert r.status_code == 200 and r.json()["output"] == "bank_01|hi"

def test_missing_and_wrong_key_401(client): ...
def test_extra_fields_rejected(client, keys):
    r = client.post("/v1/predict", json={"input": "hi", "tenant_id": "shop_02"}, headers=auth(keys["bank_01"]))
    assert r.status_code == 422
def test_not_ready_tenant_503(client, keys): ...      # tenant left in "trained" → 503 with the exact detail text
def test_ready_but_not_loaded_tenant_503(client, keys, fake): ...   # no sync yet → 503 with the exact detail text, backend never called
def test_empty_and_too_long_input_422(client, keys): ...
def test_admin_sync_requires_token_and_loads_ready(client, fake): ...   # wrong token 401; right token → fake.loaded == ready ids
```

- [x] **Step 2–4:** run → FAIL, implement, run → PASS
- [x] **Step 5: Commit** `git commit -m "gateway with fake backend"`

### Task 4.2: vLLM backend

**Files:**
- Modify: `tenanttune/gateway/backend.py` (add `VLLMBackend`)
- Test: `tests/test_vllm_backend.py`

**Interfaces:**
- Produces: `VLLMBackend(base_url: str, client: httpx.AsyncClient | None = None)`:
  - `generate` → `POST {base_url}/v1/chat/completions` with `{"model": adapter or BASE_MODEL, "messages": ..., "temperature": 0, "repetition_penalty": 1.0, "max_tokens": max_tokens}` (the penalty is sent explicitly because the server would otherwise apply the 1.1 from Qwen's `generation_config.json`, while Task 3.2 evaluates with 1.0); returns `choices[0].message.content`
  - `load_adapter` → `POST {base_url}/v1/load_lora_adapter` with `{"lora_name": name, "lora_path": path}`; a 400 whose text contains `"already"` counts as success; other errors raise `RuntimeError`
  - module entry `python -m tenanttune.gateway.app` builds `create_app(Registry(registry_path()), VLLMBackend(os.environ.get("VLLM_URL", "http://127.0.0.1:8000")), os.environ["ADMIN_TOKEN"])` and runs uvicorn on port `9000`

- [x] **Step 1: Write the failing tests** with `httpx.MockTransport`: request JSON for adapter vs base (`model` field), content returned, load payload, "already loaded" accepted, 500 raises.
- [x] **Step 2–4:** run → FAIL, implement, run → PASS
- [x] **Step 5: Commit** `git commit -m "vllm backend"`

### Task 4.3: Serving on Kaggle

**Files:**
- Create: `scripts/start_vllm.sh`, `scripts/start_gateway.sh`, `scripts/serve_check.py`

**Interfaces:**
- `start_vllm.sh` runs in the background with log `/kaggle/working/vllm.log`:
  `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True vllm serve Qwen/Qwen2.5-1.5B-Instruct --dtype float16 --enable-lora --max-lora-rank 16 --max-loras 8 --max-cpu-loras 64 --max-model-len 1024 --gpu-memory-utilization 0.85 --host 127.0.0.1 --port 8000`
- `start_gateway.sh` runs `python -m tenanttune.gateway.app` in the background, then calls `/admin/sync`
- `serve_check.py` reads `demo_keys.json` and the test sets, prints 3 real test examples per tenant with the answer next to the expected one, then one `PASS`/`FAIL` line per check and exits with an error if any fails; API keys are never printed. A wrong answer is shown but is not a failure. Checks:
  - once: a wrong key is rejected with 401
  - per tenant: the 3 answers are in its own format (a known label, or JSON with exactly its fields)
  - per tenant: answers come from its own adapter — searches the first 50 test examples for ones where another tenant's adapter, asked directly in vLLM, answers differently, and there the gateway's answer must equal the own adapter's answer; fails if no example tells two adapters apart
  - per tenant: sending another tenant's id as `tenant_id`, `model` or `adapter` is rejected with 422

- [x] **Step 1:** On Kaggle run both scripts; wait for `/health`
- [x] **Step 2:** `!python scripts/serve_check.py`
  Expected: `10 of 10 checks passed` for the three demo tenants.
- [x] **Step 3: Commit** `git commit -m "serving scripts and serve check"`

---

# Phase 5 — Scaling benchmark

**You should be able to explain:** why copies of adapters are fine for measuring speed and memory, what p50 vs p95 latency mean, what the cold-load penalty is and why hot tenants don't pay it, the memory math of 50 full models vs 1 base + 50 adapters.

### Task 5.1: Benchmark tenants

**Files:**
- Create: `tenanttune/bench/__init__.py`, `tenanttune/bench/tenants.py`
- Test: `tests/test_bench.py`

**Interfaces:**
- Consumes: `Registry`, `config.home`, `config.registry_path`
- Benchmark workspace: a folder next to the real one, named `<TENANTTUNE_HOME>_bench` (on Kaggle `/kaggle/working/workspace_bench`), with its own `registry.db`, `adapters/` and `keys.json`. It is never synced to the Hugging Face repo. The real registry, `demo_keys.json` and adapters are only read. To serve the benchmark tenants, the gateway runs with `TENANTTUNE_HOME` set to this folder.
- Produces:
  - `bench_home() -> Path` — the benchmark workspace folder
  - `open_bench_registry(sources=SOURCES) -> Registry` — copies the real registry into the benchmark workspace and keeps only the source tenants; their adapter paths still point to the real adapters
  - `remove_bench_tenants(registry) -> int` — deletes every tenant whose id is `bench_` plus a number and its adapter folder; returns how many were deleted
  - `make_bench_tenants(registry, n_total: int, sources=("bank_01", "shop_02", "legal_03")) -> dict[str, str]` — first calls `remove_bench_tenants`; creates `n_total - len(sources)` tenants `bench_001`, `bench_002`, …, round-robin over sources: same `task_type`/`task_config`, adapter folder copied, status `ready`, `metrics={"bench_copy_of": source}`; returns `{tenant_id: api_key}` for sources' keys (read from the real `demo_keys.json`) plus the new ones; all sources are checked before anything is changed
  - both functions raise `ValueError` for a registry inside the real workspace
  - CLI: `python -m tenanttune.bench.tenants --n 10` makes the tenants and writes their keys to `keys.json` in the benchmark workspace; `--remove` deletes the whole benchmark workspace

- [x] **Step 1: Write the failing tests** — n_total=10 with 3 fake ready sources → 7 bench tenants, ids `bench_001..bench_007`, adapter folders exist, sources untouched; calling again with n_total=5 leaves exactly 2 bench tenants; the real workspace is unchanged after making and removing; a registry inside the real workspace is refused.
- [x] **Step 2–4:** run → FAIL, implement, run → PASS
- [x] **Step 5: Commit** `git commit -m "benchmark tenants"`

### Task 5.2: Load test and chart

**Files:**
- Create: `tenanttune/bench/load_test.py`
- Test: `tests/test_bench.py` (add)

**Interfaces:**
- Produces:
  - `pick_tenants(tenant_ids: list[str], n: int, hot_fraction: float = 0.2, hot_traffic: float = 0.8, seed: int = 42) -> list[str]` — the first `ceil(hot_fraction * len)` ids get `hot_traffic` of requests, the rest share the remainder; every id is picked at least once when there are enough requests
  - `build_requests(inputs, n) -> list[tuple[str, str]]` — splits the requests equally over the three tasks and applies `pick_tenants` within each task, so the task mix and the questions are the same for every N
  - `load_inputs(registry, keys) -> dict[str, list[str]]` — real test examples from the real workspace; a copy uses its source's examples
  - `async run_load_test(gateway_url, keys: dict, inputs: dict[str, list[str]], n_requests=400, concurrency=8) -> dict` → `{"p50_ms", "p95_ms", "rps", "errors"}`; latency and throughput count only successful requests
  - `measure_cold_warm(gateway_url, key, text) -> tuple[float, float]` — latency of two requests in a row with the same text
  - `measure_adapter_swap(gateway_url, keys, inputs) -> tuple[float | None, float | None]` — cold and warm latency of one adapter: sends the text once so the prompt is already cached, then 10 rounds of requests to 8 other tenants (`--max-loras 8`, so the adapter is pushed off the GPU) followed by `measure_cold_warm`; returns the medians, or `None` for both when N ≤ 8 because every adapter fits on the GPU
  - every cold/warm request waits 0.2 s before its timer starts, because vLLM still runs one leftover step after an answer ends and a request sent straight away would wait for it
  - `gpu_memory_mb() -> int | None` — `nvidia-smi --id=<CUDA_VISIBLE_DEVICES> --query-gpu=memory.used --format=csv,noheader,nounits`, so only the GPU in use is counted; `None` without `nvidia-smi`
  - `run_benchmark(counts: list[int]) -> list[dict]` — stops with an error if port 8000 or 9000 is in use; starts vLLM and the gateway with the Task 4.3 scripts, the gateway on the benchmark workspace, logs in `/kaggle/working/bench_logs`; for each N in ascending order: make tenants, `/admin/sync`, warm-up 20 requests, load test, GPU memory, cold/warm; at the end, also after an error or an interrupt, stops both servers and removes the benchmark workspace
  - CLI `python -m tenanttune.bench.load_test --n-list 3,10,25,50` — runs `run_benchmark`; exits with an error if any request failed
  - Results in the real workspace, replaced on each run:
    - `results/bench.csv` (`n_tenants,p50_ms,p95_ms,rps,errors,gpu_mb,cold_ms,warm_ms,adapters_disk_mb`)
    - `results/bench.json` — the same rows plus the settings and each real adapter's size on disk
    - `results/bench.png` — four panels against N: p50/p95 latency, throughput, cold/warm latency, memory. vLLM reserves GPU memory at startup, so `gpu_mb` is flat by design and cannot show what one adapter uses; the memory panel says so and shows the adapters' size on disk next to it

- [x] **Step 1: Write the failing test**

```python
def test_pick_tenants_skew():
    ids = [f"t{i}" for i in range(10)]
    picks = pick_tenants(ids, 10_000)
    hot_share = sum(p in ids[:2] for p in picks) / len(picks)
    assert 0.77 < hot_share < 0.83 and set(picks) == set(ids)
```

  Also test: every tenant is used and the task mix is the same for N = 3, 10, 25, 50; errors are counted; the cold request really hits an evicted adapter; results are replaced, not appended; servers and benchmark tenants are cleaned up after a failure at any stage.

- [x] **Step 2–4:** run → FAIL, implement, run → PASS
- [x] **Step 5:** On Kaggle (Phase 4 servers stopped): `!python -m tenanttune.bench.load_test --n-list 3,10,25,50`
  Expected: 4 rows in `bench.csv`, `errors == 0` in every row, `cold_ms` and `warm_ms` empty for N = 3, `bench.json` and `bench.png` written; then push the workspace.
- [x] **Step 6: Commit** `git commit -m "load test and scaling chart"`

---

# Phase 6 — Demo, README, final diagram

**You should be able to explain:** the whole system end to end in 2 minutes, every number in the README, the limitations, and how you'd scale past one GPU.

### Task 6.1: Gradio demo

**Files:**
- Create: `tenanttune/demo/__init__.py`, `tenanttune/demo/app.py`
- Test: `tests/test_demo.py`

**Interfaces:**
- Consumes: the gateway's `POST /v1/predict`, `Registry` (names and status only), `demo_keys.json`, `results/eval_<tenant_id>.json`
- The demo is a normal gateway client: it never calls vLLM and never chooses an adapter.
- Produces: `python -m tenanttune.demo.app` — needs the gateway running, then opens a page with two tabs:
  - **Ask a company** — dropdown of the `ready` companies in `demo_keys.json`, their base and adapter scores on the full test set, the first 3 saved evaluation examples, a text box, and three outputs side by side: **Base model (recorded in evaluation)**, **Company adapter (live, through the gateway)** and **Correct answer**. For a saved example it also shows whether the live answer equals the adapter answer recorded in evaluation, which proves serving matches evaluation. Typed text gets only the live adapter answer. The status line shows the latency or a short error.
  - **Tenant isolation** — one button sends a wrong key (401), one sends the first company's key while asking for another company (422); both show the gateway's real reply.
  - Launched with `share=True` behind Gradio's login: username `demo`, a new random password at each start, printed once with the link. Without a share link the demo stops.
  - API keys stay on the server and never reach the page or the output. The notebook starts the demo without `ADMIN_TOKEN` and `HF_TOKEN`.
- `gradio` is imported only when the page is built, so the tests run on the Mac without it.

- [x] **Step 1: Write the failing tests** — companies and scores loaded, saved example vs typed text, match and mismatch with evaluation, short error messages, 401 and 422 cases, no key in any output, new password printed once
- [x] **Step 2–4:** run → FAIL, implement, run → PASS
- [x] **Step 5:** On Kaggle run the Phase 6 cells and open the share link
  Expected: the login is required; every saved example shows the recorded base answer next to the live adapter answer, and the live answer matches the evaluation; both isolation buttons show a rejection.
- [ ] **Step 6:** Record a 2–3 minute demo video (backup for interviews).
- [x] **Step 7: Commit** `git commit -m "gradio demo"`

### Task 6.2: README and final architecture diagram

**Files:**
- Create: `README.md`, `docs/architecture.excalidraw` (+ exported PNG)

- [ ] **Step 1:** README sections, in order: problem and why LoRA; architecture (diagram); demo GIF/video link; results (`summary.md` table, LoRA vs QLoRA table, `bench.png` + table, memory math); how to run (Mac tests, Kaggle notebook sections); design decisions (PEFT over Unsloth, vLLM multi-LoRA, SQLite, server-chosen adapter, 4-bit train / fp16 serve); limitations (copied bench adapters, synthetic shop data, single GPU, Kaggle start-up time); how it scales further (Postgres registry, object storage for adapters, several vLLM servers with each tenant pinned to one server, autoscaling on queue length).
  Known limitation: a retrained tenant keeps serving its old adapter until vLLM and the gateway are restarted. If only vLLM restarts, the gateway must be restarted too, so it syncs the adapters again.
- [ ] **Step 2:** Final Excalidraw architecture diagram drawn from the system as actually built.
- [ ] **Step 3:** Fresh-machine check: clone the repo into a new folder, `pip install -r requirements.txt`, `pytest -q` → all pass; every number in the README traced to a file in `results/`.
- [ ] **Step 4: Commit** `git commit -m "readme and architecture"`

---

## Phase checklist

| Phase | Done when |
|---|---|
| 0 | T4 confirmed, workspace sync works, GPU versions pinned |
| 1 | 3 tenants `registered`, data validated |
| 2 | 3 adapters in the workspace repo, tenants `trained`, LoRA vs QLoRA stats recorded |
| 3 | `summary.md` shows adapter > base for all 3, tenants `ready` |
| 4 | `serve_check.py` all PASS |
| 5 | `bench.csv` with N = 3, 10, 25, 50 and 0 errors |
| 6 | demo works live + video, README complete, tests pass on a fresh clone |
