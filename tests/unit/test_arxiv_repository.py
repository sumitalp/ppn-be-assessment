from unittest.mock import AsyncMock

import pytest
from sqlalchemy.exc import SQLAlchemyError

from app.repositories.arxiv_repository import AsyncPostgresRepository


@pytest.fixture
def failing_session():
    session = AsyncMock(name="session")
    session.execute = AsyncMock(
        side_effect=SQLAlchemyError("server closed the connection unexpectedly")
    )
    return session


class TestSaveBatchErrorHandling:
    async def test_rolls_back_and_reraises_on_database_error(
        self, failing_session, make_paper_dto
    ):
        repo = AsyncPostgresRepository(failing_session)

        with pytest.raises(SQLAlchemyError):
            await repo.save_batch([make_paper_dto()])

        failing_session.rollback.assert_awaited_once()

    async def test_empty_batch_is_a_no_op(self):
        session = AsyncMock(name="session")
        repo = AsyncPostgresRepository(session)

        assert await repo.save_batch([]) == 0

        session.execute.assert_not_awaited()
        session.commit.assert_not_awaited()


class TestWipeAllErrorHandling:
    async def test_rolls_back_and_reraises_on_database_error(self, failing_session):
        repo = AsyncPostgresRepository(failing_session)

        with pytest.raises(SQLAlchemyError):
            await repo.wipe_all()

        failing_session.rollback.assert_awaited_once()
