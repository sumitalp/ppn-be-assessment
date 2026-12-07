"""Unit tests for the `evaluate-retrieval` CLI command (collaborators mocked)."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from click.testing import CliRunner

from app.cli import cli


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def eval_env(monkeypatch):
    """Patches every external collaborator of the evaluate-retrieval command."""
    wait = AsyncMock(name="wait_for_services")

    embed = MagicMock(name="embed_service")
    embed.generate_embedding = AsyncMock(return_value=[0.1])
    embed_cls = MagicMock(return_value=embed)

    session = MagicMock(name="db_session")
    session.__aenter__.return_value = session
    session.__aexit__.return_value = False
    session_factory = MagicMock(return_value=session)

    repo = MagicMock(name="repository")
    repo.search_similar_papers = AsyncMock(return_value=[])
    repo_cls = MagicMock(return_value=repo)

    engine = MagicMock(name="engine")
    engine.dispose = AsyncMock()

    monkeypatch.setattr("app.cli.wait_for_services", wait)
    monkeypatch.setattr("app.cli.EmbeddingService", embed_cls)
    monkeypatch.setattr("app.cli.AsyncSessionLocal", session_factory)
    monkeypatch.setattr("app.cli.AsyncPostgresRepository", repo_cls)
    monkeypatch.setattr("app.cli.engine", engine)

    return SimpleNamespace(wait=wait, embed=embed, repo=repo, engine=engine)


def _golden_file(tmp_path, items) -> str:
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(items), encoding="utf-8")
    return str(path)


def _paper(arxiv_id: str):
    return SimpleNamespace(arxiv_id=arxiv_id)


class TestEvaluateRetrievalCommand:
    def test_passing_golden_set_exits_zero(self, runner, eval_env, tmp_path):
        golden = _golden_file(
            tmp_path,
            [{"question": "q1", "relevant_arxiv_ids": ["2101.00001v1"]}],
        )
        eval_env.repo.search_similar_papers.return_value = [
            (_paper("2101.00001v1"), 0.3)
        ]

        result = runner.invoke(cli, ["evaluate-retrieval", "--golden-set", golden])

        assert result.exit_code == 0, result.output
        assert "[PASS]" in result.output
        assert "recall@5=1.00" in result.output
        eval_env.engine.dispose.assert_awaited_once()

    def test_failing_quality_floors_exit_non_zero(self, runner, eval_env, tmp_path):
        golden = _golden_file(
            tmp_path,
            [{"question": "q1", "relevant_arxiv_ids": ["9999.99999v1"]}],
        )
        eval_env.repo.search_similar_papers.return_value = [
            (_paper("2101.00001v1"), 0.3)
        ]

        result = runner.invoke(cli, ["evaluate-retrieval", "--golden-set", golden])

        assert result.exit_code == 1
        assert "[FAIL]" in result.output

    def test_question_is_embedded_with_the_query_prefix_kind(
        self, runner, eval_env, tmp_path
    ):
        golden = _golden_file(
            tmp_path,
            [
                {
                    "question": "What is attention?",
                    "relevant_arxiv_ids": ["2101.00001v1"],
                }
            ],
        )

        runner.invoke(cli, ["evaluate-retrieval", "--golden-set", golden])

        eval_env.embed.generate_embedding.assert_awaited_once_with(
            "What is attention?", kind="query"
        )

    def test_version_suffixes_are_normalized_before_scoring(
        self, runner, eval_env, tmp_path
    ):
        golden = _golden_file(
            tmp_path,
            [{"question": "q1", "relevant_arxiv_ids": ["2101.00001"]}],
        )
        eval_env.repo.search_similar_papers.return_value = [
            (_paper("2101.00001v7"), 0.3)
        ]

        result = runner.invoke(cli, ["evaluate-retrieval", "--golden-set", golden])

        assert result.exit_code == 0, result.output

    def test_missing_golden_set_file_is_rejected(self, runner, eval_env, tmp_path):
        result = runner.invoke(
            cli, ["evaluate-retrieval", "--golden-set", str(tmp_path / "nope.json")]
        )

        assert result.exit_code != 0

    def test_empty_golden_set_is_a_no_op(self, runner, eval_env, tmp_path):
        golden = _golden_file(tmp_path, [])

        result = runner.invoke(cli, ["evaluate-retrieval", "--golden-set", golden])

        assert result.exit_code == 0, result.output
        assert "nothing to evaluate" in result.output

    def test_retrieval_uses_default_top_k(self, runner, eval_env, tmp_path):
        golden = _golden_file(
            tmp_path,
            [{"question": "q1", "relevant_arxiv_ids": ["2101.00001v1"]}],
        )

        runner.invoke(cli, ["evaluate-retrieval", "--golden-set", golden])

        kwargs = eval_env.repo.search_similar_papers.await_args.kwargs
        assert kwargs["top_k"] == 5
