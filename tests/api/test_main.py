"""API tests for app.main (FastAPI) — repository & RAG service fully mocked."""

import pytest
from sqlalchemy.exc import SQLAlchemyError


@pytest.mark.usefixtures("mock_repo")
class TestAnalyticsEndpoint:
    async def test_returns_aggregated_metrics(self, client):
        response = await client.get("/api/v1/analytics")

        assert response.status_code == 200
        data = response.json()
        assert set(data) == {
            "papers_by_category_over_time",
            "top_categories",
            "top_authors",
            "avg_authors_per_paper",
        }
        assert data["papers_by_category_over_time"] == [
            {"category": "cs.AI", "year": 2024, "paper_count": 4}
        ]
        assert data["top_authors"][0]["author_name"] == "Alice"
        # 3.45678 must be rounded to 2 decimal places by the endpoint
        assert data["avg_authors_per_paper"] == 3.46

    async def test_default_top_n_is_10(self, client, mock_repo):
        await client.get("/api/v1/analytics")

        mock_repo.get_top_categories.assert_awaited_once_with(limit=10)
        mock_repo.get_top_authors.assert_awaited_once_with(limit=10)

    async def test_custom_top_n_is_forwarded(self, client, mock_repo):
        await client.get("/api/v1/analytics?top_n=5")

        mock_repo.get_top_categories.assert_awaited_once_with(limit=5)
        mock_repo.get_top_authors.assert_awaited_once_with(limit=5)

    @pytest.mark.parametrize("top_n", [0, -1, 101])
    async def test_top_n_out_of_range_is_rejected(self, client, top_n):
        response = await client.get(f"/api/v1/analytics?top_n={top_n}")
        assert response.status_code == 422

    async def test_database_error_maps_to_503(self, client, mock_repo):
        mock_repo.get_top_categories.side_effect = SQLAlchemyError(
            "connection reset by peer"
        )

        response = await client.get("/api/v1/analytics")

        assert response.status_code == 503
        assert "Database is unavailable" in response.json()["detail"]


class TestAskEndpoint:
    async def test_returns_answer_and_sources(self, client, mock_rag):
        mock_rag.answer_question.return_value = {
            "answer": "Self-attention computes weighted sums [2101.00001v1].",
            "sources": [
                {
                    "arxiv_id": "2101.00001v1",
                    "title": "Attention Is All You Need",
                    "primary_category": "cs.AI",
                    "relevance_score": 0.85,
                }
            ],
        }

        response = await client.post(
            "/api/v1/ask", json={"question": "What is attention?", "top_k": 3}
        )

        assert response.status_code == 200
        data = response.json()
        assert data["answer"].startswith("Self-attention")
        assert data["sources"][0]["arxiv_id"] == "2101.00001v1"
        # Citation-verification fields (Q16) are part of the response contract.
        assert data["citations_valid"] is True
        assert data["invalid_citations"] == []
        mock_rag.answer_question.assert_awaited_once_with(
            question="What is attention?", top_k=3, category=None, year=None
        )

    async def test_default_top_k_is_5(self, client, mock_rag):
        await client.post("/api/v1/ask", json={"question": "What is attention?"})

        mock_rag.answer_question.assert_awaited_once_with(
            question="What is attention?", top_k=5, category=None, year=None
        )

    async def test_category_and_year_filters_are_forwarded(self, client, mock_rag):
        mock_rag.answer_question.return_value = {"answer": "ok", "sources": []}

        response = await client.post(
            "/api/v1/ask",
            json={"question": "What is attention?", "category": "cs.AI", "year": 2021},
        )

        assert response.status_code == 200
        mock_rag.answer_question.assert_awaited_once_with(
            question="What is attention?", top_k=5, category="cs.AI", year=2021
        )

    async def test_oversized_category_is_rejected(self, client):
        response = await client.post(
            "/api/v1/ask", json={"question": "Question?", "category": "x" * 51}
        )
        assert response.status_code == 422

    @pytest.mark.parametrize("year", [1900, 2101])
    async def test_year_out_of_bounds_is_rejected(self, client, year):
        response = await client.post(
            "/api/v1/ask", json={"question": "Question?", "year": year}
        )
        assert response.status_code == 422

    async def test_short_question_is_rejected(self, client):
        response = await client.post("/api/v1/ask", json={"question": "ab"})
        assert response.status_code == 422

    async def test_oversized_question_is_rejected(self, client):
        response = await client.post("/api/v1/ask", json={"question": "a" * 2001})
        assert response.status_code == 422

    @pytest.mark.parametrize("top_k", [0, 21])
    async def test_top_k_out_of_bounds_is_rejected(self, client, top_k):
        response = await client.post(
            "/api/v1/ask", json={"question": "Question?", "top_k": top_k}
        )
        assert response.status_code == 422

    async def test_runtime_error_maps_to_503(self, client, mock_rag):
        mock_rag.answer_question.side_effect = RuntimeError("Ollama is not ready")

        response = await client.post(
            "/api/v1/ask", json={"question": "What is attention?"}
        )

        assert response.status_code == 503
        assert "Ollama is not ready" in response.json()["detail"]

    async def test_unexpected_error_maps_to_500(self, client, mock_rag):
        mock_rag.answer_question.side_effect = ValueError("unexpected failure")

        response = await client.post(
            "/api/v1/ask", json={"question": "What is attention?"}
        )

        assert response.status_code == 500


class TestRouting:
    async def test_unknown_route_returns_404(self, client):
        response = await client.get("/api/v1/does-not-exist")
        assert response.status_code == 404
