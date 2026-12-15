from typing import Protocol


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
