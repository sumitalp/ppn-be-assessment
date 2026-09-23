import asyncio
import logging
import time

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
            "sortOrder": "descending",
        }
        retries: int = 0
        backoff_delay = 10.0

        while True:
            await self._throttle()

            logger.debug(
                "GET %s (start=%d, max_results=%d)", self.BASE_URL, start, max_results
            )

            async with AsyncSession(impersonate="chrome120") as session:
                response = await session.get(self.BASE_URL, params=params, timeout=30.0)

                # If (429) gets from arxiv, back off and retry
                if response.status_code == 429:
                    retries += 1
                    if retries > self.max_retries:
                        logger.error(
                            "arXiv rate limit persisted beyond %d retries — giving up.",
                            self.max_retries,
                        )
                        response.raise_for_status()

                    logger.warning(
                        f"""[Warning] HTTP 429 Rate limited by arXiv. 
                        Backing off for {backoff_delay:.1f}s 
                        (Attempt {retries}/{self.max_retries})..."""
                    )
                    await asyncio.sleep(backoff_delay)
                    backoff_delay *= 2
                    continue

                if response.status_code != 200:
                    logger.error(
                        "arXiv returned HTTP %d (start=%d, max_results=%d).",
                        response.status_code,
                        start,
                        max_results,
                    )
                    response.raise_for_status()

                logger.debug("Fetched %d bytes from arXiv.", len(response.text))
                return response.text
