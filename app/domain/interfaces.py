from typing import Protocol

from app.schemas import PaperDTO


class ArxivFetcherProtocol(Protocol):
    async def fetch(self, query: str, start: int, max_results: int) -> str: ...


class ArxivParserProtocol(Protocol):
    def parse(self, xml_content: str) -> list[PaperDTO]: ...


class StorageRepositoryProtocol(Protocol):
    async def save_batch(self, papers: list[PaperDTO]) -> int: ...
    async def wipe_all(self) -> None: ...
