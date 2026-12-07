import logging

from sqlalchemy import delete, desc, extract, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.domain.interfaces import StorageRepositoryProtocol
from app.domain.models import Author, Category, Paper, paper_authors, paper_categories
from app.schemas import PaperDTO

logger = logging.getLogger(__name__)


class AsyncPostgresRepository(StorageRepositoryProtocol):
    def __init__(self, session: AsyncSession):
        self.session = session

    async def wipe_all(self) -> None:
        try:
            await self.session.execute(delete(Paper))
            await self.session.execute(delete(Author))
            await self.session.execute(delete(Category))
            await self.session.commit()
            logger.info("Database wipe committed.")
        except SQLAlchemyError:
            await self.session.rollback()
            logger.exception("wipe_all failed — transaction rolled back.")
            raise

    async def save_batch(self, papers: list[PaperDTO]) -> int:
        if not papers:
            return 0

        try:
            all_author_names = list({name for dto in papers for name in dto.authors})
            if all_author_names:
                author_stmt = (
                    pg_insert(Author)
                    .values([{"name": name} for name in all_author_names])
                    .on_conflict_do_nothing(index_elements=["name"])
                )
                await self.session.execute(author_stmt)

            all_cat_codes = list({code for dto in papers for code in dto.categories})
            if all_cat_codes:
                cat_stmt = (
                    pg_insert(Category)
                    .values([{"code": code} for code in all_cat_codes])
                    .on_conflict_do_nothing(index_elements=["code"])
                )
                await self.session.execute(cat_stmt)

            author_res = await self.session.execute(
                select(Author).where(Author.name.in_(all_author_names))
            )
            author_map = {a.name: a for a in author_res.scalars().all()}

            cat_res = await self.session.execute(
                select(Category).where(Category.code.in_(all_cat_codes))
            )
            cat_map = {c.code: c for c in cat_res.scalars().all()}

            for dto in papers:
                stmt = (
                    pg_insert(Paper)
                    .values(
                        arxiv_id=dto.arxiv_id,
                        title=dto.title,
                        summary=dto.summary,
                        published_at=dto.published_at,
                        updated_at=dto.updated_at,
                        primary_category=dto.primary_category,
                        doi=dto.doi,
                        journal_ref=dto.journal_ref,
                        embedding=dto.embedding,
                    )
                    .on_conflict_do_update(
                        index_elements=["arxiv_id"],
                        set_={
                            "title": dto.title,
                            "summary": dto.summary,
                            "updated_at": dto.updated_at,
                            "primary_category": dto.primary_category,
                            "doi": dto.doi,
                            "journal_ref": dto.journal_ref,
                            "embedding": dto.embedding,
                        },
                    )
                )
                await self.session.execute(stmt)

                result = await self.session.execute(
                    select(Paper).where(Paper.arxiv_id == dto.arxiv_id)
                )
                paper_obj = result.scalar_one()

                paper_obj.authors = [
                    author_map[name] for name in dto.authors if name in author_map
                ]
                paper_obj.categories = [
                    cat_map[code] for code in dto.categories if code in cat_map
                ]

            await self.session.commit()
            logger.debug("Committed batch of %d papers.", len(papers))
            return len(papers)
        except SQLAlchemyError:
            await self.session.rollback()
            logger.exception(
                "save_batch failed for %d papers — transaction rolled back.",
                len(papers),
            )
            raise

    async def get_papers_by_category_over_time(self) -> list[dict]:
        """Aggregate paper count by primary category per year."""
        stmt = (
            select(
                Paper.primary_category.label("category"),
                extract("year", Paper.published_at).label("year"),
                func.count(Paper.arxiv_id).label("paper_count"),
            )
            .group_by("category", "year")
            .order_by("year", desc("paper_count"))
        )
        result = await self.session.execute(stmt)
        return [
            {
                "category": row.category,
                "year": int(row.year),
                "paper_count": row.paper_count,
            }
            for row in result.all()
        ]

    async def get_top_categories(self, limit: int = 10) -> list[dict]:
        """Top N categories by total paper count."""
        stmt = (
            select(
                paper_categories.c.category_code.label("category"),
                func.count(paper_categories.c.paper_id).label("paper_count"),
            )
            .group_by(paper_categories.c.category_code)
            .order_by(desc("paper_count"))
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return [
            {"category": row.category, "paper_count": row.paper_count}
            for row in result.all()
        ]

    async def get_top_authors(self, limit: int = 10) -> list[dict]:
        """Top N authors by number of published papers."""
        stmt = (
            select(
                Author.id.label("author_id"),
                Author.name.label("author_name"),
                func.count(paper_authors.c.paper_id).label("paper_count"),
            )
            .join(paper_authors, Author.id == paper_authors.c.author_id)
            .group_by(Author.id, Author.name)
            .order_by(desc("paper_count"))
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return [
            {
                "author_id": row.author_id,
                "author_name": row.author_name,
                "paper_count": row.paper_count,
            }
            for row in result.all()
        ]

    async def get_avg_authors_per_paper(self) -> float:
        """Calculates the average number of authors across all papers."""
        subquery = (
            select(
                paper_authors.c.paper_id,
                func.count(paper_authors.c.author_id).label("author_count"),
            )
            .group_by(paper_authors.c.paper_id)
            .subquery()
        )
        stmt = select(func.coalesce(func.avg(subquery.c.author_count), 0.0))
        result = await self.session.execute(stmt)
        return float(result.scalar_one())

    async def search_similar_papers(
        self,
        query_vector: list[float],
        top_k: int = 5,
        distance_threshold: float | None = None,
        primary_category: str | None = None,
        published_year: int | None = None,
    ) -> list[tuple[Paper, float]]:
        """
        Retrieves the top_k papers nearest to the query vector using cosine distance.
        Filters out papers whose cosine distance exceeds distance_threshold and
        optionally pre-filters by primary category / publication year (hybrid
        metadata + vector search — Q16 remediation).
        """
        if distance_threshold is None:
            distance_threshold = settings.RAG_DISTANCE_THRESHOLD

        distance_expr = Paper.embedding.cosine_distance(query_vector)

        stmt = (
            select(Paper, distance_expr.label("distance"))
            .where(Paper.embedding.is_not(None))
            .where(distance_expr <= distance_threshold)
            .order_by(distance_expr)
            .limit(top_k)
        )
        if primary_category is not None:
            stmt = stmt.where(Paper.primary_category == primary_category)
        if published_year is not None:
            stmt = stmt.where(extract("year", Paper.published_at) == published_year)

        result = await self.session.execute(stmt)
        return [(row.Paper, float(row.distance)) for row in result.all()]
