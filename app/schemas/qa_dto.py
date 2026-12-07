from pydantic import BaseModel, Field


class AskQuestionRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="Natural language question about research papers",
    )
    top_k: int | None = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of context papers to retrieve",
    )
    category: str | None = Field(
        default=None,
        max_length=50,
        description="Optional primary-category pre-filter (e.g. cs.AI)",
    )
    year: int | None = Field(
        default=None,
        ge=1991,
        le=2100,
        description="Optional publication-year pre-filter (arXiv launched in 1991)",
    )


class SourcePaperDTO(BaseModel):
    arxiv_id: str
    title: str
    primary_category: str
    relevance_score: float


class AskQuestionResponse(BaseModel):
    answer: str
    sources: list[SourcePaperDTO]
    citations_valid: bool = Field(
        default=True,
        description="Whether every citation in the answer maps to a retrieved paper",
    )
    invalid_citations: list[str] = Field(
        default_factory=list,
        description="Cited arXiv IDs that do not appear in the retrieved sources",
    )
