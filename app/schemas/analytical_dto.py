from typing import List, Optional
from pydantic import BaseModel

class CategoryTimeTrendDTO(BaseModel):
    category: str
    year: int
    paper_count: int

class TopCategoryDTO(BaseModel):
    category: str
    paper_count: int

class TopAuthorDTO(BaseModel):
    author_id: int
    author_name: str
    paper_count: int

class VisualizationMetricsResponse(BaseModel):
    papers_by_category_over_time: List[CategoryTimeTrendDTO]
    top_categories: List[TopCategoryDTO]
    top_authors: List[TopAuthorDTO]
    avg_authors_per_paper: float