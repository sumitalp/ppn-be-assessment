import asyncio
import logging
import click
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from app.core.config import settings
from app.core.db import init_db, AsyncSessionLocal, engine
from app.core.logging_config import setup_logging
from app.domain.models import Paper
from app.ingestion.arxiv_fetcher import RateLimitedArxivFetcher
from app.ingestion.arxiv_parser import ArxivXmlParser
from app.repositories.arxiv_repository import AsyncPostgresRepository
from app.services.embedding import EmbeddingService

logger = logging.getLogger(__name__)


# Retry database connections up to 10 times with exponential delay (2s, 4s, 8s...)
@retry(
    stop=stop_after_attempt(10),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    retry=retry_if_exception_type((OperationalError, httpx.ConnectError, ConnectionRefusedError)),
    reraise=True,  # Surface the original error instead of an opaque RetryError
    before_sleep=lambda retry_state: click.echo(f"Waiting for services to become ready (Attempt {retry_state.attempt_number})...")
)
async def wait_for_services(session_factory, ollama_url: str):
    # Test DB Connection
    async with session_factory() as session:
        await session.execute(text("SELECT 1"))
    
    # Test Ollama Readiness
    async with httpx.AsyncClient() as client:
        res = await client.get(ollama_url.replace("/v1", "/api/tags"), timeout=5.0)
        res.raise_for_status()
    logger.debug("Service readiness probes succeeded (Ollama at %s).", ollama_url)

@click.group()
def cli():
    """arXiv Ingestion Pipeline CLI"""
    setup_logging(settings.LOG_LEVEL)

@cli.command()
@click.option('--query', default='cat:cs.AI OR cat:cs.LG OR cat:cs.CL', help='Search query.')
@click.option('--start', default=0, type=int, help='Offset pagination index.')
@click.option('--max-results', default=100, type=int, help='Results per request.')
@click.option('--total', default=1000, type=int, help='Total records target.')
def fetch(query: str, start: int, max_results: int, total: int):
    """Fetch, parse, and persist papers with rate limiting."""
    async def _fetch():
        await init_db()
        fetcher = RateLimitedArxivFetcher(delay_seconds=3.0)
        parser = ArxivXmlParser()
        embed_service = EmbeddingService()

        current_start = start
        fetched_count = 0

        # Wait until DB and Ollama respond before starting execution
        click.echo("Checking database and Ollama service availability...")
        await wait_for_services(AsyncSessionLocal, settings.OLLAMA_BASE_URL)
        click.echo("Services are up! Executing migrations and ingestion...")

        click.echo(f"[INFO] Initializing ingestion run. Target: {total} papers...")
        logger.info("Starting ingestion run: max_results=%d, total=%d", max_results, total)

        try:
            async with AsyncSessionLocal() as session:
                repo = AsyncPostgresRepository(session)
                while fetched_count < total:
                    batch_limit = min(max_results, total - fetched_count)
                    click.echo(f"[INFO] Fetching batch at offset {current_start} (limit={batch_limit})...")

                    xml_data = await fetcher.fetch(query, start=current_start, max_results=batch_limit)
                    papers = parser.parse(xml_data)

                    if not papers:
                        click.echo("[WARN] No more records available from arXiv API.")
                        break

                    click.echo(f"Generating Ollama embeddings for {len(papers)} papers...")
                    for dto in papers:
                        combined_text = f"Title: {dto.title}. Abstract: {dto.summary}"
                        dto.embedding = await embed_service.generate_embedding(combined_text)
                    
                    count = await repo.save_batch(papers)

                    fetched_count += count
                    current_start += count
                    click.echo(f"[SUCCESS] Ingested {count} records. Overall Progress: {fetched_count}/{total}")

            click.echo("[COMPLETE] Ingestion job finished.")
            logger.info("Ingestion run completed: %d/%d papers stored.", fetched_count, total)

        except Exception:
            # Full traceback goes to the log; the user sees a clean failure
            logger.exception("Ingestion run failed after %d/%d papers.", fetched_count, total)
            raise SystemExit(1)

        finally:
            # Crucial: Dispose the async engine connection pool so Python can exit gracefully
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
            except Exception:
                logger.exception("Database wipe failed.")
                raise SystemExit(1)
            finally:
                await engine.dispose()

    asyncio.run(_wipe())

if __name__ == '__main__':
    cli()
