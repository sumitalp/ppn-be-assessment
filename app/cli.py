import asyncio
import json
import logging

import click
import httpx
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.core.config import settings
from app.core.db import AsyncSessionLocal, engine, init_db
from app.core.logging_config import setup_logging
from app.ingestion.arxiv_fetcher import RateLimitedArxivFetcher
from app.ingestion.arxiv_parser import ArxivXmlParser
from app.repositories.arxiv_repository import AsyncPostgresRepository
from app.services.citations import normalize_arxiv_id
from app.services.embedding import EmbeddingService
from app.services.retrieval_eval import evaluate_set

logger = logging.getLogger(__name__)


@retry(
    stop=stop_after_attempt(10),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    retry=retry_if_exception_type(
        (OperationalError, httpx.ConnectError, ConnectionRefusedError)
    ),
    reraise=True,
    before_sleep=lambda retry_state: click.echo(
        f"""Waiting for services to become ready 
        (Attempt {retry_state.attempt_number})..."""
    ),
)
async def wait_for_services(session_factory, ollama_url: str):
    async with session_factory() as session:
        await session.execute(text("SELECT 1"))

    async with httpx.AsyncClient() as client:
        res = await client.get(ollama_url.replace("/v1", "/api/tags"), timeout=5.0)
        res.raise_for_status()
    logger.debug("Service readiness probes succeeded (Ollama at %s).", ollama_url)


@click.group()
def cli():
    """arXiv Ingestion Pipeline CLI"""
    setup_logging(settings.LOG_LEVEL)


@cli.command()
@click.option(
    "--query", default="cat:cs.AI OR cat:cs.LG OR cat:cs.CL", help="Search query."
)
@click.option("--start", default=0, type=int, help="Offset pagination index.")
@click.option("--max-results", default=100, type=int, help="Results per request.")
@click.option("--total", default=1000, type=int, help="Total records target.")
def fetch(query: str, start: int, max_results: int, total: int):
    """Fetch, parse, and persist papers with rate limiting."""

    async def _fetch():
        await init_db()
        fetcher = RateLimitedArxivFetcher(delay_seconds=3.0)
        parser = ArxivXmlParser()
        embed_service = EmbeddingService()

        current_start = start
        fetched_count = 0

        click.echo("Checking database and Ollama service availability...")
        await wait_for_services(AsyncSessionLocal, settings.OLLAMA_BASE_URL)
        click.echo("Services are up! Executing migrations and ingestion...")

        click.echo(f"[INFO] Initializing ingestion run. Target: {total} papers...")
        logger.info(
            "Starting ingestion run: max_results=%d, total=%d", max_results, total
        )

        try:
            async with AsyncSessionLocal() as session:
                repo = AsyncPostgresRepository(session)
                while fetched_count < total:
                    batch_limit = min(max_results, total - fetched_count)
                    click.echo(
                        f"""[INFO] Fetching batch at offset {current_start} 
                        (limit={batch_limit})..."""
                    )

                    xml_data = await fetcher.fetch(
                        query, start=current_start, max_results=batch_limit
                    )
                    papers = parser.parse(xml_data)

                    if not papers:
                        click.echo("[WARN] No more records available from arXiv API.")
                        break

                    click.echo(
                        f"Generating Ollama embeddings for {len(papers)} papers..."
                    )
                    for dto in papers:
                        combined_text = f"Title: {dto.title}. Abstract: {dto.summary}"
                        # Corpus side of the nomic instruction pair (Q17):
                        # documents must be embedded with search_document:.
                        dto.embedding = await embed_service.generate_embedding(
                            combined_text, kind="document"
                        )

                    count = await repo.save_batch(papers)

                    fetched_count += count
                    current_start += count
                    click.echo(
                        f"""[SUCCESS] Ingested {count} records. Overall Progress: 
                        {fetched_count}/{total}"""
                    )

            click.echo("[COMPLETE] Ingestion job finished.")
            logger.info(
                "Ingestion run completed: %d/%d papers stored.", fetched_count, total
            )

        except Exception as e:
            logger.exception(
                "Ingestion run failed after %d/%d papers.", fetched_count, total
            )
            raise SystemExit(1) from e

        finally:
            await engine.dispose()

    asyncio.run(_fetch())


@cli.command()
def wipe():
    """Completely wipe the dataset clean (papers, authors, categories, vectors)."""

    async def _wipe():
        if click.confirm("Are you sure you want to completely purge the database?"):
            try:
                await init_db()
                async with AsyncSessionLocal() as session:
                    repo = AsyncPostgresRepository(session)
                    await repo.wipe_all()
                logger.info("Database wipe completed successfully.")
                click.echo("[SUCCESS] Database wiped successfully.")
            except Exception as e:
                logger.exception("Database wipe failed.")
                raise SystemExit(1) from e
            finally:
                await engine.dispose()

    asyncio.run(_wipe())


@cli.command("evaluate-retrieval")
@click.option(
    "--golden-set",
    "golden_set_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="JSON file: [{question, relevant_arxiv_ids}, ...].",
)
@click.option("--top-k", default=5, type=int, help="Retrieval depth per question.")
def evaluate_retrieval(golden_set_path: str, top_k: int):
    """Measure retrieval quality (recall@k, precision@k, MRR) on a golden set.

    Exits non-zero when the aggregate quality floors (mean recall@k >= 0.5,
    MRR >= 0.3) are not met, so it can double as a CI gate against a live
    database (Q16: RAG without eval is vibes).
    """

    async def _evaluate():
        try:
            with open(golden_set_path, encoding="utf-8") as fh:
                golden_set = json.load(fh)
            if not golden_set:
                click.echo("[WARN] Golden set is empty — nothing to evaluate.")
                return

            click.echo("Checking database and Ollama service availability...")
            await wait_for_services(AsyncSessionLocal, settings.OLLAMA_BASE_URL)

            embed_service = EmbeddingService()
            rankings = []
            async with AsyncSessionLocal() as session:
                repo = AsyncPostgresRepository(session)
                for index, item in enumerate(golden_set, start=1):
                    question = item["question"]
                    relevant = {
                        normalize_arxiv_id(i) for i in item["relevant_arxiv_ids"]
                    }
                    vector = await embed_service.generate_embedding(
                        question, kind="query"
                    )
                    matches = await repo.search_similar_papers(
                        query_vector=vector, top_k=top_k
                    )
                    retrieved = [
                        normalize_arxiv_id(paper.arxiv_id) for paper, _ in matches
                    ]
                    hits = len(set(retrieved) & relevant)
                    click.echo(
                        f"[{index}/{len(golden_set)}] {question} — "
                        f"{hits}/{len(relevant)} relevant papers in top {top_k}."
                    )
                    rankings.append((retrieved, relevant))

            report = evaluate_set(rankings, k=top_k)
            click.echo(
                f"\n[REPORT] questions={report.question_count} "
                f"recall@{top_k}={report.mean_recall_at_k:.2f} "
                f"precision@{top_k}={report.mean_precision_at_k:.2f} "
                f"MRR={report.mrr:.2f}"
            )
            if not report.passes:
                click.echo("[FAIL] Retrieval quality floors not met.")
                raise SystemExit(1)
            click.echo("[PASS] Retrieval quality floors met.")
        except Exception as e:
            logger.exception("Retrieval evaluation failed.")
            raise SystemExit(1) from e
        finally:
            await engine.dispose()

    asyncio.run(_evaluate())


if __name__ == "__main__":
    cli()
