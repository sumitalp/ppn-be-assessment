import logging

from openai import AsyncOpenAI

from app.core.config import settings

logger = logging.getLogger(__name__)

# nomic-embed-text is an instruction-tuned asymmetric embedding model: queries
# and corpus documents must carry the matching instruction prefixes to occupy
# comparable regions of the vector space. Embedding the raw question without
# the "search_query:" prefix silently degrades recall (see Q17 in
# INTERVIEW_QUESTIONS.md).
QUERY_PREFIX = "search_query: "
DOCUMENT_PREFIX = "search_document: "

_VALID_KINDS = ("query", "document")


class EmbeddingService:
    def __init__(self):
        self.client = AsyncOpenAI(
            base_url=settings.OLLAMA_BASE_URL,
            api_key="ollama",
        )
        self.model = settings.EMBEDDING_MODEL

    async def generate_embedding(
        self, text: str, *, kind: str = "query"
    ) -> list[float]:
        """Generates vector embeddings using local Ollama instance inside docker.

        Args:
            text: raw text to embed.
            kind: "query" for retrieval questions, "document" for corpus text
                being indexed. Selects the symmetric nomic-embed-text
                instruction prefix for each side of the similarity comparison.

        Raises:
            ValueError: if ``kind`` is not "query" or "document".
        """
        if kind not in _VALID_KINDS:
            raise ValueError(f"kind must be one of {_VALID_KINDS}, got {kind!r}")

        if not text or not text.strip():
            return []

        prefix = QUERY_PREFIX if kind == "query" else DOCUMENT_PREFIX
        cleaned_text = prefix + text.replace("\n", " ").strip()
        logger.debug(
            "Generating %s embedding for %d chars (model=%s).",
            kind,
            len(cleaned_text),
            self.model,
        )
        response = await self.client.embeddings.create(
            input=cleaned_text, model=self.model
        )
        return response.data[0].embedding
