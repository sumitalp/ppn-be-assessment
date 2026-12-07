import logging
import re
import time
from typing import Any

from openai import AsyncOpenAI

from app.core.config import settings
from app.repositories.arxiv_repository import AsyncPostgresRepository
from app.services.citations import verify_citations
from app.services.embedding import EmbeddingService

logger = logging.getLogger(__name__)

# Minimum abstract characters preserved when truncating a context block at the
# budget boundary; below this a paper is dropped rather than gutted.
_MIN_TRUNCATED_ABSTRACT_CHARS = 100

# Hard cap on rerank candidates so the listwise prompt stays bounded.
_MAX_RERANK_CANDIDATES = 50

# Tolerates numbered/bulleted lines in LLM query-rewrite output.
_LIST_MARKER_RE = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s*")


def _strip_list_marker(line: str) -> str:
    return _LIST_MARKER_RE.sub("", line).strip()


class RAGService:
    def __init__(self, repo: AsyncPostgresRepository):
        self.repo = repo
        self.embedding_service = EmbeddingService()
        self.llm_client = AsyncOpenAI(
            base_url=settings.OLLAMA_BASE_URL, api_key="ollama"
        )
        self.llm_model = settings.LLM_MODEL

    async def answer_question(
        self,
        question: str,
        top_k: int = 5,
        category: str | None = None,
        year: int | None = None,
    ) -> dict[str, Any]:
        if not question or not question.strip():
            return {
                "answer": "Please provide a valid question.",
                "sources": [],
                "citations_valid": True,
                "invalid_citations": [],
            }

        logger.info(
            "Processing question (%d chars, top_k=%d, category=%s, year=%s).",
            len(question),
            top_k,
            category,
            year,
        )

        # 1. Embed the question with the symmetric nomic query prefix (Q17).
        query_vector = await self.embedding_service.generate_embedding(
            question, kind="query"
        )

        # 2. Retrieve relevant papers from pgvector, optionally via multi-query
        #    expansion, metadata pre-filtering, and LLM reranking (Q16).
        matches = await self._retrieve(
            question=question,
            query_vector=query_vector,
            top_k=top_k,
            category=category,
            year=year,
        )

        logger.info("Vector search returned %d matching papers.", len(matches))

        if not matches:
            logger.info(
                "No papers above the relevance threshold — returning grounded fallback."
            )
            return {
                "answer": (
                    "I could not find any papers in the dataset relevant enough "
                    "to accurately answer your question."
                ),
                "sources": [],
                "citations_valid": True,
                "invalid_citations": [],
            }

        # 3. Pack the context under a character budget, most relevant first
        #    (Q16: relevance-ordered truncation instead of unbounded packing).
        context_blocks, included = self._pack_context(matches)

        sources = [
            {
                "arxiv_id": paper.arxiv_id,
                "title": paper.title,
                "primary_category": paper.primary_category,
                "relevance_score": round(1.0 - distance, 4),
            }
            for paper, distance in included
        ]

        context_str = "\n---\n".join(context_blocks)

        system_prompt = (
            "Act as an academic assistant answering user questions"
            "  strictly using the provided arXiv paper abstracts.\n"
            "Rules:\n"
            "1. Answer using ONLY the provided paper context.\n"
            "2. If the answer cannot be determined from the provided context,"
            " state clearly: "
            "'Based on the available papers, I do not have enough information to answer"
            " this question.'\n"
            "3. Cite papers inline using their ArXiv ID (e.g., [2101.00001v1]).\n"
            "4. Do NOT make up facts or use external knowledge."
        )

        user_prompt = f"Context:\n{context_str}\n\nQuestion: {question}"

        logger.debug(
            "Calling LLM %s with a %d-char context.", self.llm_model, len(user_prompt)
        )
        started = time.perf_counter()
        completion = await self.llm_client.chat.completions.create(
            model=self.llm_model,
            temperature=settings.RAG_TEMPERATURE,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        logger.info("LLM completion finished in %.2fs.", time.perf_counter() - started)

        answer_text = completion.choices[0].message.content or ""

        # 4. Verify citations against the papers that actually grounded the
        #    answer (Q15/Q16: prompted citations are now checked, not trusted).
        citation_check = verify_citations(
            answer_text, [paper.arxiv_id for paper, _ in included]
        )
        if not citation_check.is_valid:
            logger.warning(
                "Answer cited %d paper(s) outside the retrieved context: %s",
                len(citation_check.invalid),
                citation_check.invalid,
            )

        return {
            "answer": citation_check.sanitized_answer,
            "sources": sources,
            "citations_valid": citation_check.is_valid,
            "invalid_citations": citation_check.invalid,
        }

    # ------------------------------------------------------------------ #
    # Retrieval stage
    # ------------------------------------------------------------------ #

    async def _retrieve(
        self,
        question: str,
        query_vector: list[float],
        top_k: int,
        category: str | None,
        year: int | None,
    ) -> list[tuple[Any, float]]:
        """Runs the retrieval stage: hybrid search, expansion, optional rerank."""
        fetch_k = top_k
        if settings.RAG_RERANK_ENABLED:
            # Over-fetch candidates so the reranker ranks a pool larger than
            # the final context window.
            fetch_k = min(top_k * settings.RAG_OVERFETCH_FACTOR, _MAX_RERANK_CANDIDATES)

        variants = await self._query_variants(question)

        matches = await self._search(query_vector, fetch_k, category, year)

        if len(variants) > 1:
            # Multi-query retrieval (Q16): search per variant and merge,
            # keeping each paper's best (smallest) cosine distance.
            merged: dict[str, tuple[Any, float]] = {
                paper.arxiv_id: (paper, distance) for paper, distance in matches
            }
            for variant in variants[1:]:
                vector = await self.embedding_service.generate_embedding(
                    variant, kind="query"
                )
                if not vector:
                    continue
                for paper, distance in await self._search(
                    vector, fetch_k, category, year
                ):
                    existing = merged.get(paper.arxiv_id)
                    if existing is None or distance < existing[1]:
                        merged[paper.arxiv_id] = (paper, distance)
            matches = sorted(merged.values(), key=lambda match: match[1])
            logger.info(
                "Multi-query merge produced %d unique candidates.", len(matches)
            )

        if settings.RAG_RERANK_ENABLED:
            matches = await self._rerank(question, matches, top_k)

        return matches

    async def _search(
        self,
        query_vector: list[float],
        top_k: int,
        category: str | None,
        year: int | None,
    ) -> list[tuple[Any, float]]:
        """Hybrid vector + metadata search against the repository."""
        return await self.repo.search_similar_papers(
            query_vector=query_vector,
            top_k=top_k,
            distance_threshold=settings.RAG_DISTANCE_THRESHOLD,
            primary_category=category,
            published_year=year,
        )

    async def _query_variants(self, question: str) -> list[str]:
        """Returns the search variants for a question, original first.

        With ``RAG_QUERY_VARIANTS == 1`` (default) this is just ``[question]``
        — the classic single-shot retrieval. Otherwise one cheap LLM call
        rewrites the question into additional keyword-rich variants (Q16:
        query expansion). Any failure degrades gracefully to the original.
        """
        variant_count = settings.RAG_QUERY_VARIANTS
        if variant_count <= 1:
            return [question]

        prompt = (
            f"Rewrite the question below into {variant_count - 1} alternative "
            "standalone search queries for an academic paper search engine.\n"
            "Rules:\n"
            "1. Preserve the original meaning; vary terminology and specificity.\n"
            "2. One query per line. No numbering, no commentary.\n"
            f"Question: {question}"
        )
        try:
            completion = await self.llm_client.chat.completions.create(
                model=self.llm_model,
                temperature=settings.RAG_TEMPERATURE,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = completion.choices[0].message.content or ""
        except Exception:
            logger.warning(
                "Query rewriting failed — falling back to the original question."
            )
            return [question]

        variants = [
            _strip_list_marker(line) for line in raw.splitlines() if line.strip()
        ]
        variants = [v for v in variants if v][: variant_count - 1]
        if not variants:
            logger.warning(
                "Query rewriting produced no usable variants — using the original."
            )
            return [question]

        logger.info("Multi-query retrieval using %d variants.", 1 + len(variants))
        return [question, *variants]

    async def _rerank(
        self,
        question: str,
        matches: list[tuple[Any, float]],
        top_k: int,
    ) -> list[tuple[Any, float]]:
        """Listwise LLM rerank of the over-fetched candidates (Q16).

        Falls back to cosine-distance order whenever the model response cannot
        be parsed — reranking is an enhancement, never a hard dependency.
        """
        if not matches:
            return matches

        catalog = "\n".join(
            f"{index}. [{paper.arxiv_id}] {paper.title}"
            for index, (paper, _) in enumerate(matches, start=1)
        )
        prompt = (
            "Rank the academic papers below by relevance to the question.\n"
            f"Papers:\n{catalog}\n\n"
            f"Question: {question}\n\n"
            "Reply with ONLY the paper numbers, most relevant first, "
            "separated by commas (e.g. 3,1,2)."
        )
        try:
            completion = await self.llm_client.chat.completions.create(
                model=self.llm_model,
                temperature=settings.RAG_TEMPERATURE,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = completion.choices[0].message.content or ""
        except Exception:
            logger.warning("Reranking failed — keeping cosine-distance order.")
            return matches[:top_k]

        order = [int(token) for token in re.findall(r"\d+", raw)]
        seen: set[int] = set()
        ranked: list[tuple[Any, float]] = []
        for index in order:
            if 1 <= index <= len(matches) and index not in seen:
                seen.add(index)
                ranked.append(matches[index - 1])

        if not ranked:
            logger.warning(
                "Rerank response could not be parsed — keeping cosine-distance order."
            )
            return matches[:top_k]

        # Keep papers the model omitted, in cosine-distance order, so the
        # context window still receives top_k candidates.
        ranked.extend(
            match for index, match in enumerate(matches, start=1) if index not in seen
        )
        return ranked[:top_k]

    # ------------------------------------------------------------------ #
    # Context packing
    # ------------------------------------------------------------------ #

    def _pack_context(
        self, matches: list[tuple[Any, float]]
    ) -> tuple[list[str], list[tuple[Any, float]]]:
        """Packs context blocks in relevance order under a character budget.

        Q16: the context sent to the LLM is budgeted
        (``RAG_MAX_CONTEXT_CHARS``, ~4 chars/token) instead of unbounded, and
        truncated in relevance order. The most relevant paper is always
        included (hard-truncated if needed) so the model never receives an
        empty context. Papers excluded from the context are also excluded
        from the returned matches so ``sources`` reflects what the model saw.
        """
        max_chars = settings.RAG_MAX_CONTEXT_CHARS
        blocks: list[str] = []
        included: list[tuple[Any, float]] = []
        used = 0

        for position, (paper, distance) in enumerate(matches):
            header = (
                f"Paper ID: {paper.arxiv_id}\n"
                f"Title: {paper.title}\n"
                f"Published: {paper.published_at.strftime('%Y-%m-%d')}\n"
                f"Abstract: "
            )
            summary = paper.summary
            remaining = max_chars - used

            if len(header) + len(summary) + 1 <= remaining:
                blocks.append(f"{header}{summary}\n")
                included.append((paper, distance))
                used += len(header) + len(summary) + 1
                continue

            # Budget boundary: this block does not fit.
            keep = remaining - len(header) - len("...")
            if position == 0:
                # Always ground on at least the best paper, truncated.
                keep = max(keep, 0)
            elif keep < _MIN_TRUNCATED_ABSTRACT_CHARS:
                # Not enough room for a meaningful snippet — stop here.
                break
            blocks.append(f"{header}{summary[:keep]}...\n")
            included.append((paper, distance))
            break  # budget exhausted

        if len(included) < len(matches):
            logger.info(
                "Context budget (%d chars) reached: %d/%d retrieved papers included.",
                max_chars,
                len(included),
                len(matches),
            )
        return blocks, included
