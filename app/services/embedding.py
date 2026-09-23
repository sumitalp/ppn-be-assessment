import logging

from openai import AsyncOpenAI

from app.core.config import settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    def __init__(self):
        self.client = AsyncOpenAI(
            base_url=settings.OLLAMA_BASE_URL,
            api_key="ollama",
        )
        self.model = settings.EMBEDDING_MODEL

    async def generate_embedding(self, text: str) -> list[float]:
        """Generates vector embeddings using local Ollama instance inside docker."""
        if not text or not text.strip():
            return []

        cleaned_text = text.replace("\n", " ").strip()
        logger.debug(
            "Generating embedding for %d chars (model=%s).",
            len(cleaned_text),
            self.model,
        )
        response = await self.client.embeddings.create(
            input=cleaned_text, model=self.model
        )
        return response.data[0].embedding
