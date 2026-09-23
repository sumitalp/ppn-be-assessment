from datetime import datetime

from pydantic import BaseModel, ConfigDict


class PaperDTO(BaseModel):
    arxiv_id: str
    title: str
    summary: str
    published_at: datetime
    updated_at: datetime
    primary_category: str
    categories: list[str]
    authors: list[str]
    doi: str | None = None
    journal_ref: str | None = None
    embedding: list[float] | None = None

    model_config = ConfigDict(from_attributes=True)
