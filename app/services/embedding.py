from typing import List
from openai import AsyncOpenAI
from app.core.config import settings

class EmbeddingService:
    def __init__(self):
        self.client = AsyncOpenAI(
            base_url=settings.OLLAMA_BASE_URL,
            api_key="ollama"  # Ollama doesn't require a real API key
        )
        # self.ollama_url = "http://127.0.0.1:11434/api/embeddings"
        self.model = settings.EMBEDDING_MODEL

    async def generate_embedding(self, text: str) -> List[float]:
        """Generates vector embeddings using local Ollama instance."""
        if not text or not text.strip():
            return []

        cleaned_text = text.replace("\n", " ").strip()
        response = await self.client.embeddings.create(
            input=cleaned_text,
            model=self.model
        )
        return response.data[0].embedding
