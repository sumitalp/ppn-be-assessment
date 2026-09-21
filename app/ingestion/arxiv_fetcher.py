import asyncio
import time
import httpx
from app.domain.interfaces import ArxivFetcherProtocol

class RateLimitedArxivFetcher(ArxivFetcherProtocol):
    BASE_URL = "http://export.arxiv.org/api/query"

    def __init__(self, delay_seconds: float = 3.0):
        self.delay_seconds = delay_seconds
        self._last_request_time: float = 0.0

    async def _throttle(self):
        now = time.monotonic()
        elapsed = now - self._last_request_time
        if self._last_request_time > 0.0 and elapsed < self.delay_seconds:
            await asyncio.sleep(self.delay_seconds - elapsed)
        self._last_request_time = time.monotonic()

    async def fetch(self, query: str, start: int, max_results: int) -> str:
        await self._throttle()
        params = {
            "search_query": query,
            "start": start,
            "max_results": max_results,
            "sortBy": "submittedDate",
            "sortOrder": "descending"
        }
        async with httpx.AsyncClient(follow_redirects=True) as client:
            response = await client.get(self.BASE_URL, params=params, timeout=30.0)
            response.raise_for_status()
            return response.text
