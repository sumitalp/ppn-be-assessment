"""Unit tests for the Pydantic DTOs in app.schemas."""

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.schemas import (
    AskQuestionRequest,
    AskQuestionResponse,
    PaperDTO,
    SourcePaperDTO,
    VisualizationMetricsResponse,
)


class TestAskQuestionRequest:
    def test_valid_minimal_payload(self):
        req = AskQuestionRequest(question="What is attention?")
        assert req.question == "What is attention?"
        assert req.top_k == 5  # default

    @pytest.mark.parametrize("top_k", [1, 5, 20])
    def test_top_k_within_bounds_is_accepted(self, top_k):
        assert AskQuestionRequest(question="Question?", top_k=top_k).top_k == top_k

    @pytest.mark.parametrize("top_k", [0, -1, 21, 100])
    def test_top_k_out_of_bounds_is_rejected(self, top_k):
        with pytest.raises(ValidationError):
            AskQuestionRequest(question="Question?", top_k=top_k)

    def test_question_shorter_than_min_length_is_rejected(self):
        with pytest.raises(ValidationError):
            AskQuestionRequest(question="ab")

    # Security: unbounded questions would be forwarded wholesale to the
    # embedding service and the LLM (DoS vector).
    def test_question_longer_than_max_length_is_rejected(self):
        with pytest.raises(ValidationError):
            AskQuestionRequest(question="a" * 2001)

    def test_question_at_max_length_boundary_is_accepted(self):
        req = AskQuestionRequest(question="a" * 2000)
        assert len(req.question) == 2000

    def test_optional_filters_default_to_none(self):
        req = AskQuestionRequest(question="Question?")
        assert req.category is None
        assert req.year is None

    def test_category_and_year_filters_are_accepted(self):
        req = AskQuestionRequest(question="Question?", category="cs.AI", year=2021)
        assert req.category == "cs.AI"
        assert req.year == 2021

    @pytest.mark.parametrize(
        "payload",
        [
            {"category": "x" * 51},
            {"year": 1990},
            {"year": 2101},
        ],
    )
    def test_filter_bounds_are_enforced(self, payload):
        with pytest.raises(ValidationError):
            AskQuestionRequest(question="Question?", **payload)


class TestAskQuestionResponse:
    def test_round_trip_serialization(self):
        resp = AskQuestionResponse(
            answer="Because of self-attention [2101.00001v1].",
            sources=[
                SourcePaperDTO(
                    arxiv_id="2101.00001v1",
                    title="Attention Is All You Need",
                    primary_category="cs.AI",
                    relevance_score=0.75,
                )
            ],
        )
        data = resp.model_dump()
        assert data["sources"][0]["relevance_score"] == 0.75
        assert AskQuestionResponse.model_validate(data) == resp

    def test_citation_verification_fields_default_clean(self):
        resp = AskQuestionResponse(answer="ok", sources=[])

        data = resp.model_dump()

        assert data["citations_valid"] is True
        assert data["invalid_citations"] == []


class TestVisualizationMetricsResponse:
    def test_aggregates_payload_shape(self):
        payload = VisualizationMetricsResponse(
            papers_by_category_over_time=[
                {"category": "cs.AI", "year": 2024, "paper_count": 4}
            ],
            top_categories=[{"category": "cs.AI", "paper_count": 9}],
            top_authors=[{"author_id": 1, "author_name": "Alice", "paper_count": 3}],
            avg_authors_per_paper=3.46,
        )
        data = payload.model_dump()
        assert data["papers_by_category_over_time"][0]["year"] == 2024
        assert data["avg_authors_per_paper"] == 3.46


class TestPaperDTO:
    def test_from_attributes_mapping(self):
        row = SimpleNamespace(
            arxiv_id="2101.00001v1",
            title="Title",
            summary="Summary",
            published_at=datetime(2021, 1, 1, tzinfo=UTC),
            updated_at=datetime(2021, 1, 2, tzinfo=UTC),
            primary_category="cs.AI",
            categories=["cs.AI"],
            authors=["Alice"],
            doi=None,
            journal_ref=None,
            embedding=None,
        )
        dto = PaperDTO.model_validate(row)
        assert dto.arxiv_id == "2101.00001v1"
        assert dto.embedding is None
