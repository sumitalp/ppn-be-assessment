import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, Depends, Query, HTTPException, status
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from app.core.db import get_db, engine
from app.repositories.arxiv_repository import AsyncPostgresRepository
from app.services.rag_service import RAGService
from app.schemas import VisualizationMetricsResponse, AskQuestionResponse, AskQuestionRequest


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Retry database connection until Postgres is ready
    retries = 10
    while retries > 0:
        try:
            async with engine.begin() as conn:
                await conn.execute(text("SELECT 1;"))
            print("[INFO] Successfully connected to PostgreSQL.")
            break
        except Exception as e:
            retries -= 1
            print(f"[WARN] Database not ready yet ({e}). Retrying in 2 seconds... ({retries} left)")
            await asyncio.sleep(2)
    
    yield
    
    # Shutdown logic
    await engine.dispose()

app = FastAPI(
    title="arXiv Visualization API",
    description="Provides aggregated analytics computed directly from PostgreSQL.",
    version="1.0.0",
    lifespan=lifespan
)

@app.get("/api/v1/analytics", response_model=VisualizationMetricsResponse)
async def get_visualization_metrics(
    top_n: int = Query(default=10, ge=1, le=100, description="Top N limit for categories and authors"),
    db: AsyncSession = Depends(get_db)
):
    repo = AsyncPostgresRepository(db)
    
    category_time = await repo.get_papers_by_category_over_time()
    top_categories = await repo.get_top_categories(limit=top_n)
    top_authors = await repo.get_top_authors(limit=top_n)
    avg_authors = await repo.get_avg_authors_per_paper()

    return {
        "papers_by_category_over_time": category_time,
        "top_categories": top_categories,
        "top_authors": top_authors,
        "avg_authors_per_paper": round(avg_authors, 2)
    }

@app.post(
    "/api/v1/ask",
    response_model=AskQuestionResponse,
    status_code=status.HTTP_200_OK,
    summary="Ask natural-language questions grounded on paper abstracts"
)
async def ask_rag_question(
    payload: AskQuestionRequest,
    db: AsyncSession = Depends(get_db)
):
    try:
        repo = AsyncPostgresRepository(db)
        rag_service = RAGService(repo)
        result = await rag_service.answer_question(
            question=payload.question,
            top_k=payload.top_k
        )
        return result
    except RuntimeError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while processing your question: {str(e)}"
        )
