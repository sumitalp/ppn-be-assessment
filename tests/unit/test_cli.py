"""Unit tests for the Click CLI in app.cli (all collaborators mocked)."""

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from click.testing import CliRunner
from sqlalchemy.sql.elements import TextClause

from app.cli import cli, wait_for_services

DEFAULT_QUERY = "cat:cs.AI OR cat:cs.LG OR cat:cs.CL"


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def cli_env(monkeypatch):
    """Patches every external collaborator of the `fetch`/`wipe` commands."""
    init_db = AsyncMock(name="init_db")
    wait = AsyncMock(name="wait_for_services")

    fetcher = MagicMock(name="fetcher")
    fetcher.fetch = AsyncMock(return_value="<feed/>")
    fetcher_cls = MagicMock(return_value=fetcher)

    parser = MagicMock(name="parser")
    parser.parse = MagicMock(return_value=[])
    parser_cls = MagicMock(return_value=parser)

    embed = MagicMock(name="embed_service")
    embed.generate_embedding = AsyncMock(return_value=[0.5])
    embed_cls = MagicMock(return_value=embed)

    session = MagicMock(name="db_session")
    session.__aenter__.return_value = session
    session.__aexit__.return_value = False
    session_factory = MagicMock(return_value=session)

    repo = MagicMock(name="repository")
    repo.save_batch = AsyncMock(side_effect=lambda papers: len(papers))
    repo.wipe_all = AsyncMock()
    repo_cls = MagicMock(return_value=repo)

    engine = MagicMock(name="engine")
    engine.dispose = AsyncMock()

    monkeypatch.setattr("app.cli.init_db", init_db)
    monkeypatch.setattr("app.cli.wait_for_services", wait)
    monkeypatch.setattr("app.cli.RateLimitedArxivFetcher", fetcher_cls)
    monkeypatch.setattr("app.cli.ArxivXmlParser", parser_cls)
    monkeypatch.setattr("app.cli.EmbeddingService", embed_cls)
    monkeypatch.setattr("app.cli.AsyncSessionLocal", session_factory)
    monkeypatch.setattr("app.cli.AsyncPostgresRepository", repo_cls)
    monkeypatch.setattr("app.cli.engine", engine)

    return SimpleNamespace(
        init_db=init_db,
        wait=wait,
        fetcher=fetcher,
        fetcher_cls=fetcher_cls,
        parser=parser,
        embed=embed,
        repo=repo,
        engine=engine,
    )


class TestFetchCommand:
    def test_batches_until_total_reached(self, runner, cli_env, make_paper_dto):
        cli_env.parser.parse.side_effect = [
            [make_paper_dto(arxiv_id=f"2405.0000{i}v1") for i in (1, 2)],
            [make_paper_dto(arxiv_id=f"2405.0000{i}v1") for i in (3, 4)],
            [make_paper_dto(arxiv_id="2405.00005v1")],
        ]

        result = runner.invoke(cli, ["fetch", "--total", "5", "--max-results", "2"])

        assert result.exit_code == 0, result.output
        assert "[COMPLETE]" in result.output

        calls = cli_env.fetcher.fetch.await_args_list
        assert len(calls) == 3
        assert calls[0].args == (DEFAULT_QUERY,)
        assert calls[0].kwargs == {"start": 0, "max_results": 2}
        assert calls[1].kwargs == {"start": 2, "max_results": 2}
        assert calls[2].kwargs == {"start": 4, "max_results": 1}

        assert cli_env.repo.save_batch.await_count == 3
        assert cli_env.embed.generate_embedding.await_count == 5

    def test_stops_early_when_api_returns_no_papers(self, runner, cli_env):
        cli_env.parser.parse.return_value = []

        result = runner.invoke(cli, ["fetch", "--total", "10"])

        assert result.exit_code == 0, result.output
        assert "No more records available" in result.output
        cli_env.repo.save_batch.assert_not_awaited()

    def test_uses_default_options(self, runner, cli_env, make_paper_dto):
        cli_env.parser.parse.return_value = [make_paper_dto()]

        result = runner.invoke(cli, ["fetch", "--total", "1"])

        assert result.exit_code == 0, result.output
        cli_env.fetcher_cls.assert_called_once_with(delay_seconds=3.0)
        assert cli_env.fetcher.fetch.await_args.args == (DEFAULT_QUERY,)

    def test_embeds_title_plus_abstract_and_attaches_vector(
        self, runner, cli_env, make_paper_dto
    ):
        dto = make_paper_dto()
        cli_env.parser.parse.return_value = [dto]

        runner.invoke(cli, ["fetch", "--total", "1"])

        expected_text = f"Title: {dto.title}. Abstract: {dto.summary}"
        cli_env.embed.generate_embedding.assert_awaited_once_with(
            expected_text, kind="document"
        )
        assert dto.embedding == [0.5]

    def test_engine_is_disposed_after_success(self, runner, cli_env, make_paper_dto):
        cli_env.parser.parse.return_value = [make_paper_dto()]
        runner.invoke(cli, ["fetch", "--total", "1"])
        cli_env.engine.dispose.assert_awaited_once()

    def test_engine_is_disposed_even_on_failure(self, runner, cli_env):
        cli_env.fetcher.fetch.side_effect = RuntimeError("arXiv unreachable")

        result = runner.invoke(cli, ["fetch", "--total", "2"])

        assert result.exit_code != 0
        cli_env.engine.dispose.assert_awaited_once()

    def test_failure_is_logged_without_raw_traceback(self, runner, cli_env, caplog):
        cli_env.fetcher.fetch.side_effect = RuntimeError("arXiv unreachable")

        with caplog.at_level(logging.ERROR, logger="app.cli"):
            result = runner.invoke(cli, ["fetch", "--total", "2"])

        assert result.exit_code == 1
        assert "Traceback (most recent call last)" not in result.output
        assert "Ingestion run failed" in caplog.text

    def test_waits_for_services_before_ingesting(self, runner, cli_env, make_paper_dto):
        cli_env.parser.parse.return_value = [make_paper_dto()]
        runner.invoke(cli, ["fetch", "--total", "1"])
        cli_env.wait.assert_awaited_once()


class TestWipeCommand:
    def test_confirmed_wipe_purges_database(self, runner, cli_env):
        result = runner.invoke(cli, ["wipe"], input="y\n")

        assert result.exit_code == 0, result.output
        cli_env.repo.wipe_all.assert_awaited_once()
        assert "wiped successfully" in result.output

    def test_declined_wipe_does_nothing(self, runner, cli_env):
        result = runner.invoke(cli, ["wipe"], input="n\n")

        assert result.exit_code == 0, result.output
        cli_env.repo.wipe_all.assert_not_awaited()
        assert "wiped successfully" not in result.output

    def test_wipe_failure_is_logged_and_exits_cleanly(self, runner, cli_env, caplog):
        cli_env.repo.wipe_all.side_effect = RuntimeError("database exploded")

        with caplog.at_level(logging.ERROR, logger="app.cli"):
            result = runner.invoke(cli, ["wipe"], input="y\n")

        assert result.exit_code == 1
        assert "Traceback (most recent call last)" not in result.output
        assert "Database wipe failed" in caplog.text
        cli_env.engine.dispose.assert_awaited_once()


class TestWaitForServices:
    """Direct tests against the real (tenacity-decorated) helper.

    Regression guard: SQLAlchemy 2.0 requires textual SQL to be wrapped in
    text(...) — a raw "SELECT 1" string raises ArgumentError.
    """

    @pytest.fixture
    def http_ok(self, monkeypatch):
        response = MagicMock(name="response")
        response.raise_for_status = MagicMock()
        client = MagicMock(name="httpx_client")
        client.__aenter__.return_value = client
        client.__aexit__.return_value = False
        client.get = AsyncMock(return_value=response)
        monkeypatch.setattr("app.cli.httpx.AsyncClient", MagicMock(return_value=client))
        return client

    @staticmethod
    def _session_factory(execute_mock):
        session = MagicMock(name="session")
        session.__aenter__.return_value = session
        session.__aexit__.return_value = False
        session.execute = execute_mock
        return MagicMock(name="session_factory", return_value=session)

    async def test_db_probe_uses_a_text_clause(self, http_ok):
        execute = AsyncMock()
        factory = self._session_factory(execute)

        await wait_for_services(factory, "http://ollama:11434/v1")

        probe = execute.await_args.args[0]
        assert isinstance(probe, TextClause)

    async def test_ollama_readiness_url_derived_from_base_url(self, http_ok):
        execute = AsyncMock()
        factory = self._session_factory(execute)

        await wait_for_services(factory, "http://ollama:11434/v1")

        http_ok.get.assert_awaited_once_with(
            "http://ollama:11434/api/tags", timeout=5.0
        )

    async def test_retries_on_connection_refused(self, http_ok):
        # Note: the ~2s tenacity wait between attempts is intentionally real.
        execute = AsyncMock(side_effect=[ConnectionRefusedError(), None])
        factory = self._session_factory(execute)

        await wait_for_services(factory, "http://ollama:11434/v1")

        assert execute.await_count == 2
