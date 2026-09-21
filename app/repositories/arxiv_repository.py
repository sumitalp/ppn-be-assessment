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

    async def wipe_all()-> None:
        """Cascades deletion across core entities, junction tables, and embeddings."""
        await self.session.execute(delete(Paper))
        await self.session.execute(delete(Author))
        await self.session.execute(delete(Category))
        await self.session.commit()

    async def save_batch(self, papers: List[PaperDTO]) -> int:
        """Upserts records safely to keep database and downstream RAG indices consistent."""
        for dto in papers:
            # Upsert paper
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

            result = await self.session.execute(select(Paper).where(Paper.arxiv_id == dto.arxiv_id))
            paper_obj = result.scalar_one()

            # Upsert Authors
            authors_list = []
            for name in dto.authors:
                auth_stmt = pg_insert(Author).values(name=name).on_conflict_do_nothing(index_elements=['name'])
                await self.session.execute(auth_stmt)
                
                auth_res = await self.session.execute(select(Author).where(Author.name == name))
                authors_list.append(auth_res.scalar_one())

            # Upsert Categories
            categories_list = []
            for code in dto.categories:
                cat_stmt = pg_insert(Category).values(code=code).on_conflict_do_nothing(index_elements=['code'])
                await self.session.execute(cat_stmt)

                cat_res = await self.session.execute(select(Category).where(Category.code == code))
                categories_list.append(cat_res.scalar_one())

            paper_obj.authors = authors_list
            paper_obj.categories = categories_list

        await self.session.commit()
        return len(papers)
