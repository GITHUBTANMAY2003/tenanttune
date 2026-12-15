import os
import secrets
import time
from typing import Annotated

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field

from tenanttune.config import MAX_INPUT_CHARS, MAX_NEW_TOKENS, registry_path
from tenanttune.gateway.backend import Backend, BackendError, VLLMBackend
from tenanttune.registry import Registry, Tenant
from tenanttune.templates import build_messages


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input: str = Field(min_length=1, max_length=MAX_INPUT_CHARS)


def create_app(registry: Registry, backend: Backend, admin_token: str) -> FastAPI:
    if not admin_token:
        raise ValueError("admin_token must not be empty")
    app = FastAPI(title="TenantTune")
    bearer = HTTPBearer(auto_error=False)
    loaded = set()

    def current_tenant(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]) -> Tenant:
        tenant = registry.get_by_api_key(credentials.credentials) if credentials else None
        if tenant is None:
            raise HTTPException(401, "missing or invalid API key", headers={"WWW-Authenticate": "Bearer"})
        return tenant

    def require_admin(x_admin_token: Annotated[str, Header()] = "") -> None:
        if not secrets.compare_digest(x_admin_token.encode(), admin_token.encode()):
            raise HTTPException(401, "missing or invalid admin token")

    @app.exception_handler(BackendError)
    async def backend_error(request: Request, error: BackendError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=502)

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.post("/v1/predict")
    async def predict(body: PredictRequest, tenant: Annotated[Tenant, Depends(current_tenant)]) -> dict:
        if tenant.status != "ready":
            raise HTTPException(503, f"tenant {tenant.tenant_id} is not ready (status: {tenant.status})")
        if tenant.tenant_id not in loaded:
            raise HTTPException(503, f"tenant {tenant.tenant_id} is not loaded yet")
        messages = build_messages(tenant.task_type, tenant.task_config, body.input)
        start = time.perf_counter()
        output = await backend.generate(messages, tenant.tenant_id, MAX_NEW_TOKENS)
        latency_ms = round((time.perf_counter() - start) * 1000, 1)
        return {"tenant_id": tenant.tenant_id, "output": output, "latency_ms": latency_ms}

    @app.post("/admin/sync", dependencies=[Depends(require_admin)])
    async def sync() -> dict:
        new = [tenant for tenant in registry.list("ready") if tenant.tenant_id not in loaded]
        for tenant in new:
            await backend.load_adapter(tenant.tenant_id, tenant.adapter_path)
            loaded.add(tenant.tenant_id)
        return {"loaded": [tenant.tenant_id for tenant in new]}

    return app


def main():
    backend = VLLMBackend(os.environ.get("VLLM_URL", "http://127.0.0.1:8000"))
    app = create_app(Registry(registry_path()), backend, os.environ["ADMIN_TOKEN"])
    uvicorn.run(app, port=9000)


if __name__ == "__main__":
    main()
