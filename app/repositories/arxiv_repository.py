from typing import List
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, delete
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.domain.models import Paper, Author, Category
from app.schemas import PaperDTO
from app.domain.interfaces import StorageRepositoryProtocol

class AsyncPostgresRepository(StorageRepositoryProtocol):
    def __init__(self, session: AsyncSession):
        self.session = session

    async def wipe_all(self) -> None:
        """Cascades deletion across core entities, junction tables, and embeddings."""
        await self.session.execute(delete(Paper))
        await self.session.execute(delete(Author))
        await self.session.execute(delete(Category))
        await self.session.commit()

    async def save_batch(self, papers: List[PaperDTO]) -> int:
        """Upserts records safely using set-based operations to eliminate N+1 queries."""
        if not papers:
            return 0

        # 1. Deduplicate & Bulk Upsert Authors
        all_author_names = list({name for dto in papers for name in dto.authors})
        if all_author_names:
            author_stmt = pg_insert(Author).values(
                [{"name": name} for name in all_author_names]
            ).on_conflict_do_nothing(index_elements=['name'])
            await self.session.execute(author_stmt)

        # 2. Deduplicate & Bulk Upsert Categories
        all_cat_codes = list({code for dto in papers for code in dto.categories})
        if all_cat_codes:
            cat_stmt = pg_insert(Category).values(
                [{"code": code} for code in all_cat_codes]
            ).on_conflict_do_nothing(index_elements=['code'])
            await self.session.execute(cat_stmt)

        # Fetch persisted Authors & Categories map in 2 batch queries
        author_res = await self.session.execute(
            select(Author).where(Author.name.in_(all_author_names))
        )
        author_map = {a.name: a for a in author_res.scalars().all()}

        cat_res = await self.session.execute(
            select(Category).where(Category.code.in_(all_cat_codes))
        )
        cat_map = {c.code: c for c in cat_res.scalars().all()}

        # 3. Process Papers and Junction Links
        for dto in papers:
            stmt = pg_insert(Paper).values(
                arxiv_id=dto.arxiv_id,
                title=dto.title,
                summary=dto.summary,
                published_at=dto.published_at,
                updated_at=dto.updated_at,
                primary_category=dto.primary_category,
                doi=dto.doi,
                journal_ref=dto.journal_ref
            ).on_conflict_do_update(
                index_elements=['arxiv_id'],
                set_={
                    'title': dto.title,
                    'summary': dto.summary,
                    'updated_at': dto.updated_at,
                    'primary_category': dto.primary_category,
                    'doi': dto.doi,
                    'journal_ref': dto.journal_ref
                }
            )
            await self.session.execute(stmt)

            # Re-fetch paper ORM object to manage relationship associations safely
            result = await self.session.execute(
                select(Paper).where(Paper.arxiv_id == dto.arxiv_id)
            )
            paper_obj = result.scalar_one()

            paper_obj.authors = [author_map[name] for name in dto.authors if name in author_map]
            paper_obj.categories = [cat_map[code] for code in dto.categories if code in cat_map]

        await self.session.commit()
        return len(papers)
