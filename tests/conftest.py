"""
Shared pytest fixtures and environment bootstrapping.

IMPORTANT: the environment variables below are injected BEFORE any `app.*`
import so that `app.core.config.Settings` (which requires OLLAMA_BASE_URL /
EMBEDDING_MODEL / LLM_MODEL and has no defaults for them) can be constructed
inside the hermetic test container, where no .env file exists (it is
docker-ignored).

Every test in this suite is fully mocked: no PostgreSQL, Ollama, or arXiv
connectivity is ever required.
"""
import os
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

os.environ.setdefault("POSTGRES_USER", "postgres")
os.environ.setdefault("POSTGRES_PASSWORD", "postgres")
os.environ.setdefault("POSTGRES_HOST", "localhost")
os.environ.setdefault("POSTGRES_PORT", "5432")
os.environ.setdefault("POSTGRES_DB", "arxiv_db")
os.environ.setdefault("OLLAMA_BASE_URL", "http://localhost:11434/v1")
os.environ.setdefault("EMBEDDING_MODEL", "nomic-embed-text")
os.environ.setdefault("LLM_MODEL", "qwen3.5:4b")

import pytest
from httpx import ASGITransport, AsyncClient

from app.repositories.arxiv_repository import AsyncPostgresRepository
from app.schemas import PaperDTO


# --------------------------------------------------------------------------- #
# Ingestion fixtures: arXiv Atom XML builders                                 #
# --------------------------------------------------------------------------- #
@pytest.fixture
def make_atom_entry():
    """Builds a single <entry> XML block; pass None to omit an element."""
    def _make(
        entry_id="http://arxiv.org/abs/2101.00001v1",
        title="A Great Paper",
        summary="An abstract.",
        published="2021-01-01T12:30:00Z",
        updated="2021-01-02T08:00:00Z",
        authors=("Alice", "Bob"),
        categories=("cs.AI", "cs.LG"),
        primary_category="cs.AI",
        doi="10.1000/xyz123",
        journal_ref="Nature 2021",
    ):
        parts = ["<entry>"]
        if entry_id is not None:
            parts.append(f"<id>{entry_id}</id>")
        if updated is not None:
            parts.append(f"<updated>{updated}</updated>")
        if published is not None:
            parts.append(f"<published>{published}</published>")
        if title is not None:
            parts.append(f"<title>{title}</title>")
        if summary is not None:
            parts.append(f"<summary>{summary}</summary>")
        for author in authors or ():
            parts.append(f"<author><name>{author}</name></author>")
        if primary_category is not None:
            parts.append(f'<arxiv:primary_category term="{primary_category}"/>')
        for code in categories or ():
            parts.append(f'<category term="{code}"/>')
        if doi is not None:
            parts.append(f"<arxiv:doi>{doi}</arxiv:doi>")
        if journal_ref is not None:
            parts.append(f"<arxiv:journal_ref>{journal_ref}</arxiv:journal_ref>")
        parts.append("</entry>")
        return "".join(parts)

    return _make


@pytest.fixture
def wrap_feed():
    """Wraps entry XML blocks into a namespaced arXiv Atom <feed> document."""
    def _wrap(entries_xml: str) -> str:
        return (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<feed xmlns="http://www.w3.org/2005/Atom" '
            'xmlns:arxiv="http://arxiv.org/schemas/atom">'
            f"{entries_xml}"
            "</feed>"
        )

    return _wrap


@pytest.fixture
def valid_atom_xml(make_atom_entry, wrap_feed):
    return wrap_feed(make_atom_entry())


# --------------------------------------------------------------------------- #
# DTO factory                                                                  #
# --------------------------------------------------------------------------- #
@pytest.fixture
def make_paper_dto():
    def _make(**overrides) -> PaperDTO:
        payload = dict(
            arxiv_id="2101.00001v1",
            title="Attention Is All You Need",
            summary="We propose the Transformer architecture.",
            published_at=datetime(2021, 1, 1, tzinfo=timezone.utc),
            updated_at=datetime(2021, 1, 2, tzinfo=timezone.utc),
            primary_category="cs.AI",
            categories=["cs.AI", "cs.LG"],
            authors=["Alice", "Bob"],
            doi="10.1000/xyz123",
            journal_ref="Nature 2021",
            embedding=None,
        )
        payload.update(overrides)
        return PaperDTO(**payload)

    return _make


def make_paper_row(**overrides):
    """Mimics a Paper ORM row (only the attributes RAGService touches)."""
    attrs = dict(
        arxiv_id="2101.00001v1",
        title="Attention Is All You Need",
        summary="We propose the Transformer architecture.",
        published_at=datetime(2021, 1, 1, tzinfo=timezone.utc),
        primary_category="cs.AI",
    )
    attrs.update(overrides)
    return SimpleNamespace(**attrs)


# --------------------------------------------------------------------------- #
# API fixtures (httpx ASGI client + mocked repository / RAG service)           #
# --------------------------------------------------------------------------- #
@pytest.fixture
def mock_repo():
    repo = AsyncMock(spec=AsyncPostgresRepository)
    repo.get_papers_by_category_over_time.return_value = [
        {"category": "cs.AI", "year": 2024, "paper_count": 4}
    ]
    repo.get_top_categories.return_value = [{"category": "cs.AI", "paper_count": 9}]
    repo.get_top_authors.return_value = [
        {"author_id": 1, "author_name": "Alice", "paper_count": 3}
    ]
    repo.get_avg_authors_per_paper.return_value = 3.45678
    return repo


@pytest.fixture
def mock_rag(monkeypatch):
    from app.services.rag_service import RAGService

    rag = AsyncMock(spec=RAGService)
    rag.answer_question.return_value = {"answer": "mocked answer", "sources": []}
    monkeypatch.setattr("app.main.RAGService", MagicMock(return_value=rag))
    return rag


@pytest.fixture
async def client(mock_repo, monkeypatch):
    from app import main as main_module
    from app.core.db import get_db

    monkeypatch.setattr(
        "app.main.AsyncPostgresRepository", MagicMock(return_value=mock_repo)
    )

    async def _override_get_db():
        yield MagicMock(name="db_session")

    main_module.app.dependency_overrides[get_db] = _override_get_db
    transport = ASGITransport(app=main_module.app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as ac:
        yield ac
    main_module.app.dependency_overrides.clear()

