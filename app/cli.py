import asyncio
import click
from sqlalchemy import select
from app.core.db import init_db, AsyncSessionLocal, engine
from app.domain.models import Paper
from app.ingestion.arxiv_fetcher import RateLimitedArxivFetcher
from app.ingestion.arxiv_parser import ArxivXmlParser
from app.repositories.arxiv_repository import AsyncPostgresRepository
from app.services.embedding import EmbeddingService

@click.group()
def cli():
    """arXiv Ingestion Pipeline CLI"""
    pass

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

        click.echo(f"[INFO] Initializing ingestion run. Target: {total} papers...")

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

        finally:
            # Crucial: Dispose the async engine connection pool so Python can exit gracefully
            await engine.dispose()

    asyncio.run(_fetch())

@cli.command()
def wipe():
    """Completely wipe the dataset clean (papers, authors, categories, vectors)."""
    async def _wipe():
        if click.confirm("Are you sure you want to completely purge the database?"):
            await init_db()
            async with AsyncSessionLocal() as session:
                repo = AsyncPostgresRepository(session)
                await repo.wipe_all()
            click.echo("[SUCCESS] Database wiped successfully.")

    asyncio.run(_wipe())

if __name__ == '__main__':
    cli()
