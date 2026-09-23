import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.ingestion.arxiv_fetcher import RateLimitedArxivFetcher


class FakeHTTPError(Exception):
    """Mimics curl_cffi's HTTPError raised by raise_for_status()."""


class FakeResponse:
    def __init__(self, status_code: int, text: str = "<feed/>"):
        self.status_code = status_code
        self.text = text

    def raise_for_status(self):
        raise FakeHTTPError(f"HTTP {self.status_code}")


@pytest.fixture
def http(monkeypatch):
    """Patches curl_cffi.AsyncSession used inside the fetcher module."""
    session = MagicMock(name="curl_session")
    session.__aenter__.return_value = session
    session.__aexit__.return_value = False
    session.get = AsyncMock(return_value=FakeResponse(200, "<feed>ok</feed>"))
    factory = MagicMock(name="AsyncSession_cls", return_value=session)
    monkeypatch.setattr("app.ingestion.arxiv_fetcher.AsyncSession", factory)
    return SimpleNamespace(session=session, factory=factory)


@pytest.fixture
def sleep_mock(monkeypatch):
    mock = AsyncMock(name="asyncio.sleep")
    monkeypatch.setattr("app.ingestion.arxiv_fetcher.asyncio.sleep", mock)
    return mock


@pytest.fixture
def fetcher():
    return RateLimitedArxivFetcher(delay_seconds=4.0, max_retries=5)


class TestSuccessfulFetch:
    async def test_returns_response_body(self, fetcher, http, sleep_mock):
        result = await fetcher.fetch("cat:cs.AI", start=5, max_results=10)
        assert result == "<feed>ok</feed>"

    async def test_sends_expected_params_and_url(self, fetcher, http, sleep_mock):
        await fetcher.fetch("cat:cs.AI", start=5, max_results=10)
        http.session.get.assert_awaited_once_with(
            "http://export.arxiv.org/api/query",
            params={
                "search_query": "cat:cs.AI",
                "start": 5,
                "max_results": 10,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            },
            timeout=30.0,
        )

    async def test_uses_chrome_impersonation(self, fetcher, http, sleep_mock):
        await fetcher.fetch("cat:cs.AI", start=0, max_results=1)
        http.factory.assert_called_once_with(impersonate="chrome120")

    async def test_first_request_is_not_delayed(self, fetcher, http, sleep_mock):
        await fetcher.fetch("cat:cs.AI", start=0, max_results=1)
        sleep_mock.assert_not_awaited()


class TestThrottling:
    async def test_consecutive_request_waits_out_remaining_delay(
        self, fetcher, http, sleep_mock
    ):
        fetcher._last_request_time = time.monotonic() - 1.0  # 1s of 4s elapsed
        await fetcher.fetch("cat:cs.AI", start=0, max_results=1)

        sleep_mock.assert_awaited_once()
        slept_for = sleep_mock.await_args.args[0]
        assert slept_for == pytest.approx(3.0, abs=0.5)


class TestErrorHandling:
    async def test_429_backs_off_exponentially_then_recovers(
        self, fetcher, http, sleep_mock
    ):
        http.session.get.side_effect = [
            FakeResponse(429),
            FakeResponse(429),
            FakeResponse(200, "recovered"),
        ]

        result = await fetcher.fetch("cat:cs.AI", start=0, max_results=1)

        assert result == "recovered"
        assert http.session.get.await_count == 3
        slept_durations = [call.args[0] for call in sleep_mock.await_args_list]
        assert 10.0 in slept_durations  # first backoff
        assert 20.0 in slept_durations  # second backoff (doubled)

    async def test_429_beyond_max_retries_raises(self, http, sleep_mock):
        fetcher = RateLimitedArxivFetcher(delay_seconds=4.0, max_retries=2)
        http.session.get.side_effect = [FakeResponse(429)] * 10

        with pytest.raises(FakeHTTPError):
            await fetcher.fetch("cat:cs.AI", start=0, max_results=1)

        # initial attempt + 2 retries before giving up
        assert http.session.get.await_count == 3

    async def test_non_429_error_raises_immediately(self, fetcher, http, sleep_mock):
        http.session.get.return_value = FakeResponse(500)

        with pytest.raises(FakeHTTPError):
            await fetcher.fetch("cat:cs.AI", start=0, max_results=1)

        assert http.session.get.await_count == 1
