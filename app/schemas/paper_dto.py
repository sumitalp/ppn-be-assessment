from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, ConfigDict

class PaperDTO(BaseModel):
    arxiv_id: str
    title: str
    summary: str
    published_at: datetime
    updated_at: datetime
    primary_category: str
    categories: List[str]
    authors: List[str]
    doi: Optional[str] = None
    journal_ref: Optional[str] = None
    embedding: Optional[List[float]] = None

    model_config = ConfigDict(from_attributes=True)
