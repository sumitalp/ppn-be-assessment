"""Unit tests for app.services.rag_service.RAGService (repo/LLM/embeddings mocked)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.repositories.arxiv_repository import AsyncPostgresRepository
from app.services.rag_service import RAGService
from tests.conftest import make_paper_row


def _completion(text: str):
    message = SimpleNamespace(content=text)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


@pytest.fixture
def rag(monkeypatch):
    repo = AsyncMock(spec=AsyncPostgresRepository)

    embed_instance = MagicMock(name="embedding_service")
    embed_instance.generate_embedding = AsyncMock(return_value=[0.1, 0.2, 0.3])
    monkeypatch.setattr(
        "app.services.rag_service.EmbeddingService",
        MagicMock(return_value=embed_instance),
    )

    llm = MagicMock(name="llm_client")
    llm.chat.completions.create = AsyncMock(return_value=_completion("LLM answer"))
    monkeypatch.setattr("app.services.rag_service.AsyncOpenAI", lambda **kw: llm)

    service = RAGService(repo)
    return SimpleNamespace(
        service=service,
        repo=repo,
        embed=embed_instance,
        llm_create=llm.chat.completions.create,
    )


class TestQuestionValidation:
    @pytest.mark.parametrize("question", ["", "   "])
    async def test_blank_question_returns_fallback(self, rag, question):
        result = await rag.service.answer_question(question)

        assert result["answer"] == "Please provide a valid question."
        assert result["sources"] == []
        rag.embed.generate_embedding.assert_not_awaited()

    async def test_out_of_domain_question_returns_honest_fallback(self, rag):
        rag.repo.search_similar_papers.return_value = []

        result = await rag.service.answer_question("What is the meaning of life?")

        assert "could not find any papers" in result["answer"]
        assert result["sources"] == []
        rag.llm_create.assert_not_awaited()


class TestHappyPath:
    async def test_answer_and_sources_are_returned(self, rag):
        rag.repo.search_similar_papers.return_value = [(make_paper_row(), 0.25)]

        result = await rag.service.answer_question("What is attention?")

        assert result["answer"] == "LLM answer"
        assert len(result["sources"]) == 1

    async def test_llm_receives_system_and_user_prompt(self, rag):
        paper = make_paper_row()
        rag.repo.search_similar_papers.return_value = [(paper, 0.25)]

        await rag.service.answer_question("What is attention?")

        rag.llm_create.assert_awaited_once()
        messages = rag.llm_create.await_args.kwargs["messages"]
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        # Context grounding: the paper must be present in the user prompt
        assert paper.arxiv_id in messages[1]["content"]
        assert paper.title in messages[1]["content"]
        assert paper.summary in messages[1]["content"]

    async def test_published_date_is_formatted_in_prompt(self, rag):
        rag.repo.search_similar_papers.return_value = [(make_paper_row(), 0.25)]

        await rag.service.answer_question("What is attention?")

        user_prompt = rag.llm_create.await_args.kwargs["messages"][1]["content"]
        assert "Published: 2021-01-01" in user_prompt

    async def test_multiple_matches_are_joined_into_context(self, rag):
        first = make_paper_row(arxiv_id="2101.00001v1")
        second = make_paper_row(arxiv_id="2101.00002v1", title="Second Paper")
        rag.repo.search_similar_papers.return_value = [(first, 0.1), (second, 0.2)]

        result = await rag.service.answer_question("Compare papers")

        user_prompt = rag.llm_create.await_args.kwargs["messages"][1]["content"]
        assert "2101.00001v1" in user_prompt
        assert "2101.00002v1" in user_prompt
        assert "\n---\n" in user_prompt
        assert len(result["sources"]) == 2


class TestRetrievalParameters:
    async def test_top_k_and_threshold_are_forwarded(self, rag):
        rag.repo.search_similar_papers.return_value = []

        await rag.service.answer_question("Question?", top_k=7)

        rag.repo.search_similar_papers.assert_awaited_once_with(
            query_vector=[0.1, 0.2, 0.3], top_k=7, distance_threshold=0.60
        )

    async def test_query_embedding_is_generated_from_question(self, rag):
        rag.repo.search_similar_papers.return_value = []

        await rag.service.answer_question("What is attention?")

        rag.embed.generate_embedding.assert_awaited_once_with("What is attention?")


class TestSourceMapping:
    @pytest.mark.parametrize(
        "distance, expected_score",
        [(0.25, 0.75), (0.123456, 0.8765), (0.6, 0.4)],
    )
    async def test_relevance_score_is_rounded_inverse_distance(
        self, rag, distance, expected_score
    ):
        rag.repo.search_similar_papers.return_value = [(make_paper_row(), distance)]

        result = await rag.service.answer_question("Question?")

        assert result["sources"][0]["relevance_score"] == expected_score

    async def test_source_fields_are_mapped_from_paper(self, rag):
        rag.repo.search_similar_papers.return_value = [(make_paper_row(), 0.25)]

        result = await rag.service.answer_question("Question?")

        source = result["sources"][0]
        assert source["arxiv_id"] == "2101.00001v1"
        assert source["title"] == "Attention Is All You Need"
        assert source["primary_category"] == "cs.AI"


class TestErrorPropagation:
    async def test_llm_failure_propagates(self, rag):
        rag.repo.search_similar_papers.return_value = [(make_paper_row(), 0.25)]
        rag.llm_create.side_effect = RuntimeError("llm crashed")

        with pytest.raises(RuntimeError, match="llm crashed"):
            await rag.service.answer_question("Question?")
