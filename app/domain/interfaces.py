from typing import Protocol, List
from app.schemas import PaperDTO

class ArxivFetcherProtocol(Protocol):
    async def fetch(self, query: str, start: int, max_results: int) -> str:
        ...

class ArxivParserProtocol(Protocol):
    def parse(self, xml_content: str) -> List[PaperDTO]:
        ...

class StorageRepositoryProtocol(Protocol):
    async def save_batch(self, papers: List[PaperDTO]) -> int:
        ...
    async def wipe_all(self) -> None:
        ...
