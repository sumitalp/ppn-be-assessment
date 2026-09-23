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


class SourcePaperDTO(BaseModel):
    arxiv_id: str
    title: str
    primary_category: str
    relevance_score: float


class AskQuestionResponse(BaseModel):
    answer: str
    sources: list[SourcePaperDTO]
