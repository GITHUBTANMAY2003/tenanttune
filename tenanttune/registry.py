import hashlib
import json
import secrets
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from tenanttune.config import validate_tenant_id

TASK_TYPES = ("classify", "json_extract")
STATUSES = ("registered", "trained", "ready")
TRANSITIONS = {
    "registered": ("trained",),
    "trained": ("trained", "ready"),
    "ready": ("trained",),
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS tenants (
    tenant_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    task_type TEXT NOT NULL,
    task_config TEXT NOT NULL,
    status TEXT NOT NULL,
    adapter_path TEXT,
    metrics TEXT NOT NULL,
    api_key_hash TEXT NOT NULL UNIQUE
)
"""


@dataclass
class Tenant:
    tenant_id: str
    name: str
    task_type: str
    task_config: dict
    status: str
    adapter_path: str | None
    metrics: dict


def _hash_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode()).hexdigest()


def _to_tenant(row: sqlite3.Row) -> Tenant:
    return Tenant(
        tenant_id=row["tenant_id"],
        name=row["name"],
        task_type=row["task_type"],
        task_config=json.loads(row["task_config"]),
        status=row["status"],
        adapter_path=row["adapter_path"],
        metrics=json.loads(row["metrics"]),
    )


class Registry:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        with self._connect() as conn:
            conn.execute(SCHEMA)

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _require(self, tenant_id: str) -> Tenant:
        tenant = self.get(tenant_id)
        if tenant is None:
            raise ValueError(f"unknown tenant {tenant_id!r}")
        return tenant

    def add_tenant(self, tenant_id: str, name: str, task_type: str, task_config: dict) -> str:
        validate_tenant_id(tenant_id)
        if task_type not in TASK_TYPES:
            raise ValueError(f"invalid task_type {task_type!r}: use one of {TASK_TYPES}")
        if self.get(tenant_id) is not None:
            raise ValueError(f"tenant {tenant_id!r} already exists")
        api_key = "tt_" + secrets.token_urlsafe(24)
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO tenants (tenant_id, name, task_type, task_config, status, metrics, api_key_hash)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (tenant_id, name, task_type, json.dumps(task_config), "registered", "{}", _hash_key(api_key)),
            )
        return api_key

    def get(self, tenant_id: str) -> Tenant | None:
        validate_tenant_id(tenant_id)
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM tenants WHERE tenant_id = ?", (tenant_id,)).fetchone()
        return _to_tenant(row) if row else None

    def get_by_api_key(self, api_key: str) -> Tenant | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM tenants WHERE api_key_hash = ?", (_hash_key(api_key),)).fetchone()
        return _to_tenant(row) if row else None

    def list(self, status: str | None = None) -> list[Tenant]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM tenants WHERE ? IS NULL OR status = ? ORDER BY tenant_id", (status, status)
            ).fetchall()
        return [_to_tenant(row) for row in rows]

    def set_status(self, tenant_id: str, status: str) -> None:
        current = self._require(tenant_id).status
        if status not in TRANSITIONS[current]:
            raise ValueError(f"cannot change status of {tenant_id!r} from {current!r} to {status!r}")
        with self._connect() as conn:
            conn.execute("UPDATE tenants SET status = ? WHERE tenant_id = ?", (status, tenant_id))

    def set_adapter(self, tenant_id: str, path: str) -> None:
        self._require(tenant_id)
        with self._connect() as conn:
            conn.execute("UPDATE tenants SET adapter_path = ? WHERE tenant_id = ?", (path, tenant_id))

    def update_metrics(self, tenant_id: str, new: dict) -> None:
        metrics = {**self._require(tenant_id).metrics, **new}
        with self._connect() as conn:
            conn.execute("UPDATE tenants SET metrics = ? WHERE tenant_id = ?", (json.dumps(metrics), tenant_id))

    def delete(self, tenant_id: str) -> None:
        validate_tenant_id(tenant_id)
        with self._connect() as conn:
            conn.execute("DELETE FROM tenants WHERE tenant_id = ?", (tenant_id,))
