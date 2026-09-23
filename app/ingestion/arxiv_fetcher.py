import asyncio
import time
import logging
from curl_cffi.requests import AsyncSession
from app.domain.interfaces import ArxivFetcherProtocol


logger = logging.getLogger(__name__)

class RateLimitedArxivFetcher(ArxivFetcherProtocol):
    BASE_URL = "http://export.arxiv.org/api/query"

    def __init__(self, delay_seconds: float = 4.0, max_retries: int = 5):
        self.delay_seconds = delay_seconds
        self._last_request_time: float = 0.0
        self.max_retries = max_retries

    async def _throttle(self):
        now = time.monotonic()
        elapsed = now - self._last_request_time
        if self._last_request_time > 0.0 and elapsed < self.delay_seconds:
            await asyncio.sleep(self.delay_seconds - elapsed)
        self._last_request_time = time.monotonic()

    async def fetch(self, query: str, start: int, max_results: int) -> str:
        params = {
            "search_query": query,
            "start": start,
            "max_results": max_results,
            "sortBy": "submittedDate",
            "sortOrder": "descending"
        }
        retries: int = 0
        backoff_delay = 10.0  # Initial wait time after 429

        while True:
            await self._throttle()
            
            async with AsyncSession(impersonate="chrome120") as session:
                response = await session.get(self.BASE_URL, params=params, timeout=30.0)
                
                # If rate-limited (429), back off and retry
                if response.status_code == 429:
                    retries += 1
                    if retries > self.max_retries:
                        response.raise_for_status()
                    
                    logger.warning(f"[Warning] HTTP 429 Rate limited by arXiv. Backing off for {backoff_delay:.1f}s (Attempt {retries}/{self.max_retries})...")
                    await asyncio.sleep(backoff_delay)
                    backoff_delay *= 2  # Exponential backoff (10s, 20s, 40s...)
                    continue

                if response.status_code != 200:
                    response.raise_for_status()

                return response.text
