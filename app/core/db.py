import asyncio
import logging
from pathlib import Path

from alembic.config import Config
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from alembic import command
from app.core.config import settings

logger = logging.getLogger(__name__)

ALEMBIC_SCRIPT_DIR = Path(__file__).resolve().parents[2] / "alembic"

engine = create_async_engine(settings.DATABASE_URL, echo=False, future=True)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False,
)


def _upgrade_to_head() -> None:
    """
    Apply every pending Alembic migration (equivalent to `alembic upgrade head`).
    """
    alembic_cfg = Config()
    alembic_cfg.set_main_option("script_location", str(ALEMBIC_SCRIPT_DIR))
    command.upgrade(alembic_cfg, "head")


async def init_db():
    """
    Initialise the database schema by running all migrations to head.
    """
    await asyncio.to_thread(_upgrade_to_head)
    logger.info("Database schema initialised via Alembic.")


async def get_db():
    async with AsyncSessionLocal() as session:
        yield session
