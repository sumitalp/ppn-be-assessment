import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.db import engine, get_db
from app.core.logging_config import setup_logging
from app.repositories.arxiv_repository import AsyncPostgresRepository
from app.schemas import (
    AskQuestionRequest,
    AskQuestionResponse,
    VisualizationMetricsResponse,
)
from app.services.rag_service import RAGService

logger = logging.getLogger(__name__)


DB_CONNECT_RETRIES = 10
DB_RETRY_WAIT_SECONDS = 2


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging(settings.LOG_LEVEL)

    # Startup: Retry database connection until Postgres is ready
    retries = DB_CONNECT_RETRIES
    while retries > 0:
        try:
            async with engine.begin() as conn:
                await conn.execute(text("SELECT 1;"))
            logger.info("Successfully connected to PostgreSQL.")
            break
        except Exception as e:
            retries -= 1
            logger.warning(
                "Database not ready yet (%s). Retrying in %d seconds... "
                "(%d retries left)",
                e,
                DB_RETRY_WAIT_SECONDS,
                retries,
            )
            await asyncio.sleep(DB_RETRY_WAIT_SECONDS)

    else:
        raise RuntimeError(
            f"""Could not connect to PostgreSQL after {DB_CONNECT_RETRIES} attempts. 
            Aborting startup."""
        )

    yield

    logger.info("Disposing database engine connection pool on shutdown.")
    await engine.dispose()


app = FastAPI(
    title="arXiv Visualization API",
    description="Provides aggregated analytics computed directly from PostgreSQL.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(SQLAlchemyError)
async def database_exception_handler(request: Request, exc: SQLAlchemyError):
    logger.exception(
        "Database error while handling %s %s", request.method, request.url.path
    )
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": "Database is unavailable. Please try again later."},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception(
        "Unhandled error while handling %s %s", request.method, request.url.path
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An unexpected internal error occurred."},
    )


@app.get("/api/v1/analytics", response_model=VisualizationMetricsResponse)
async def get_visualization_metrics(
    top_n: int = Query(
        default=10, ge=1, le=100, description="Top N limit for categories and authors"
    ),
    db: AsyncSession = Depends(get_db),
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
        "avg_authors_per_paper": round(avg_authors, 2),
    }


@app.post(
    "/api/v1/ask",
    response_model=AskQuestionResponse,
    status_code=status.HTTP_200_OK,
    summary="Ask natural-language questions grounded on paper abstracts",
)
async def ask_rag_question(
    payload: AskQuestionRequest, db: AsyncSession = Depends(get_db)
):
    try:
        repo = AsyncPostgresRepository(db)
        rag_service = RAGService(repo)
        result = await rag_service.answer_question(
            question=payload.question,
            top_k=payload.top_k,
            category=payload.category,
            year=payload.year,
        )
        return result
    except RuntimeError as e:
        logger.error("RAG pipeline unavailable: %s", e)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e)
        ) from e
    except SQLAlchemyError:
        raise
    except Exception as exc:
        logger.exception("Unexpected failure while answering question")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while processing your question.",
        ) from exc
