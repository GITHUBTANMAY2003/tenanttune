import logging
from typing import Protocol

import httpx

from tenanttune.config import BASE_MODEL

TIMEOUT_SECONDS = 60

logger = logging.getLogger(__name__)


class BackendError(RuntimeError):
    pass


class Backend(Protocol):
    async def generate(self, messages: list[dict], adapter: str | None, max_tokens: int) -> str: ...

    async def load_adapter(self, name: str, path: str) -> None: ...


class FakeBackend:
    def __init__(self):
        self.loaded = []

    async def generate(self, messages: list[dict], adapter: str | None, max_tokens: int) -> str:
        return f"{adapter}|{messages[-1]['content']}"

    async def load_adapter(self, name: str, path: str) -> None:
        self.loaded.append(name)


class VLLMBackend:
    def __init__(self, base_url: str, client: httpx.AsyncClient | None = None):
        self.base_url = base_url.rstrip("/")
        self.client = client or httpx.AsyncClient(timeout=TIMEOUT_SECONDS)

    async def _post(self, path: str, body: dict) -> httpx.Response:
        try:
            return await self.client.post(self.base_url + path, json=body)
        except httpx.HTTPError as error:
            logger.error("request to %s failed: %r", path, error)
            raise BackendError("cannot reach the model server") from error

    def _check(self, response: httpx.Response) -> None:
        if not response.is_success:
            logger.error("%s returned %s: %s", response.url, response.status_code, response.text)
            raise BackendError(f"model server returned an error (status {response.status_code})")

    async def generate(self, messages: list[dict], adapter: str | None, max_tokens: int) -> str:
        body = {
            "model": adapter or BASE_MODEL,
            "messages": messages,
            "temperature": 0,
            "repetition_penalty": 1.0,
            "max_tokens": max_tokens,
        }
        response = await self._post("/v1/chat/completions", body)
        self._check(response)
        try:
            return response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise BackendError("model server sent an unexpected response") from error

    async def load_adapter(self, name: str, path: str) -> None:
        response = await self._post("/v1/load_lora_adapter", {"lora_name": name, "lora_path": path})
        if response.status_code == 400 and "already" in response.text:
            return
        self._check(response)
