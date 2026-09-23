# app/services/rag_service.py
import logging
import time
from typing import Dict, Any, List
from openai import AsyncOpenAI
from app.repositories.arxiv_repository import AsyncPostgresRepository
from app.services.embedding import EmbeddingService
from app.core.config import settings

logger = logging.getLogger(__name__)


class RAGService:
    def __init__(self, repo: AsyncPostgresRepository):
        self.repo = repo
        self.embedding_service = EmbeddingService()
        self.llm_client = AsyncOpenAI(
            base_url=settings.OLLAMA_BASE_URL,
            api_key="ollama"
        )
        self.llm_model = settings.LLM_MODEL

    async def answer_question(self, question: str, top_k: int = 5) -> Dict[str, Any]:
        if not question or not question.strip():
            return {
                "answer": "Please provide a valid question.",
                "sources": []
            }

        logger.info("Processing question (%d chars, top_k=%d).", len(question), top_k)

        # 1. Generate local query embedding via Ollama
        query_vector = await self.embedding_service.generate_embedding(question)

        # 2. Retrieve relevant papers from pgvector (Cosine Distance <= 0.60)
        matches = await self.repo.search_similar_papers(
            query_vector=query_vector,
            top_k=top_k,
            distance_threshold=0.60
        )

        logger.info("Vector search returned %d matching papers.", len(matches))

        # 3. Honest fallback for out-of-domain / weak matches
        if not matches:
            logger.info("No papers above the relevance threshold — returning grounded fallback.")
            return {
                "answer": "I could not find any papers in the dataset relevant enough to accurately answer your question.",
                "sources": []
            }

        # 4. Construct Context & Source Attribution
        context_blocks = []
        sources = []

        for paper, distance in matches:
            context_blocks.append(
                f"Paper ID: {paper.arxiv_id}\n"
                f"Title: {paper.title}\n"
                f"Published: {paper.published_at.strftime('%Y-%m-%d')}\n"
                f"Abstract: {paper.summary}\n"
            )
            sources.append({
                "arxiv_id": paper.arxiv_id,
                "title": paper.title,
                "primary_category": paper.primary_category,
                "relevance_score": round(1.0 - distance, 4)
            })

        context_str = "\n---\n".join(context_blocks)

        system_prompt = (
            "You are an academic assistant answering user questions strictly using the provided arXiv paper abstracts.\n"
            "Rules:\n"
            "1. Answer using ONLY the provided paper context.\n"
            "2. If the answer cannot be determined from the provided context, state clearly: "
            "'Based on the available papers, I do not have enough information to answer this question.'\n"
            "3. Cite papers inline using their ArXiv ID (e.g., [2101.00001v1]).\n"
            "4. Do NOT make up facts or use external knowledge."
        )

        user_prompt = f"Context:\n{context_str}\n\nQuestion: {question}"

        # 5. Local LLM Completion via Ollama
        logger.debug("Calling LLM %s with a %d-char context.", self.llm_model, len(user_prompt))
        started = time.perf_counter()
        completion = await self.llm_client.chat.completions.create(
            model=self.llm_model,
            temperature=0.1,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
        )
        logger.info("LLM completion finished in %.2fs.", time.perf_counter() - started)

        answer_text = completion.choices[0].message.content

        return {
            "answer": answer_text,
            "sources": sources
        }
