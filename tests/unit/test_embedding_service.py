from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.core.config import settings
from app.services.embedding import EmbeddingService


@pytest.fixture
def openai_mock(monkeypatch):
    create = AsyncMock(name="embeddings.create")
    client = MagicMock(name="openai_client")
    client.embeddings.create = create
    factory = MagicMock(name="AsyncOpenAI_cls", return_value=client)
    monkeypatch.setattr("app.services.embedding.AsyncOpenAI", factory)
    return SimpleNamespace(create=create, client=client, factory=factory)


def _embed_response(vector):
    return SimpleNamespace(data=[SimpleNamespace(embedding=vector)])


class TestInputValidation:
    async def test_empty_string_returns_empty_list(self, openai_mock):
        service = EmbeddingService()
        assert await service.generate_embedding("") == []
        openai_mock.create.assert_not_awaited()

    async def test_whitespace_only_returns_empty_list(self, openai_mock):
        service = EmbeddingService()
        assert await service.generate_embedding("   \n\t ") == []
        openai_mock.create.assert_not_awaited()


class TestTextPreparation:
    async def test_newlines_are_replaced_and_text_is_stripped(self, openai_mock):
        openai_mock.create.return_value = _embed_response([0.1, 0.2])
        service = EmbeddingService()

        await service.generate_embedding("  Title line\nSecond line\n ")

        openai_mock.create.assert_awaited_once_with(
            input="Title line Second line", model=settings.EMBEDDING_MODEL
        )

    async def test_uses_configured_embedding_model(self, openai_mock):
        openai_mock.create.return_value = _embed_response([0.5])
        service = EmbeddingService()
        assert service.model == settings.EMBEDDING_MODEL


class TestClientBehaviour:
    async def test_client_is_configured_for_local_ollama(self, openai_mock):
        EmbeddingService()
        openai_mock.factory.assert_called_once_with(
            base_url=settings.OLLAMA_BASE_URL, api_key="ollama"
        )

    async def test_returns_first_embedding_vector(self, openai_mock):
        expected = [0.1, -0.2, 0.3]
        openai_mock.create.return_value = _embed_response(expected)

        result = await EmbeddingService().generate_embedding("some text")

        assert result == expected

    async def test_underlying_api_error_propagates(self, openai_mock):
        openai_mock.create.side_effect = RuntimeError("ollama down")

        with pytest.raises(RuntimeError, match="ollama down"):
            await EmbeddingService().generate_embedding("some text")
