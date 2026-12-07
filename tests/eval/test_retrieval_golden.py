"""Golden-set retrieval evaluation (Q16 remediation).

NOT part of the hermetic suite: these tests need a live database with
ingested papers and a reachable Ollama embedding service. They are skipped
by default and opt-in via an env var:

    RUN_LIVE_EVAL=1 python -m pytest tests/eval -v

For a CLI-driven run with CI-gate semantics (non-zero exit on failure):

    docker compose run --rm ingestion python -m app.cli evaluate-retrieval \
        --golden-set tests/eval/golden_set.json --top-k 5

IMPORTANT: the shipped golden_set.json lists canonical papers (Attention,
scaling laws, ViT, ...). Curate it against YOUR ingested corpus — the
relevant_arxiv_ids must exist in your database for the floors to be
meaningful.
"""

import asyncio
import json
import os
from pathlib import Path

import pytest

from app.services.retrieval_eval import evaluate_set

pytestmark = [
    pytest.mark.live_eval,
    pytest.mark.skipif(
        os.environ.get("RUN_LIVE_EVAL") != "1",
        reason="live evaluation needs a running db + Ollama;"
        " opt in with RUN_LIVE_EVAL=1",
    ),
]

GOLDEN_SET_PATH = Path(__file__).parent / "golden_set.json"
TOP_K = 5


@pytest.fixture(scope="module")
def rankings() -> list[tuple[list[str], set[str]]]:
    from app.core.db import AsyncSessionLocal, engine
    from app.repositories.arxiv_repository import AsyncPostgresRepository
    from app.services.citations import normalize_arxiv_id
    from app.services.embedding import EmbeddingService

    async def _run() -> list[tuple[list[str], set[str]]]:
        embed = EmbeddingService()
        golden = json.loads(GOLDEN_SET_PATH.read_text(encoding="utf-8"))
        results: list[tuple[list[str], set[str]]] = []
        async with AsyncSessionLocal() as session:
            repo = AsyncPostgresRepository(session)
            for item in golden:
                vector = await embed.generate_embedding(item["question"], kind="query")
                matches = await repo.search_similar_papers(
                    query_vector=vector, top_k=TOP_K
                )
                retrieved = [normalize_arxiv_id(p.arxiv_id) for p, _ in matches]
                relevant = {normalize_arxiv_id(i) for i in item["relevant_arxiv_ids"]}
                results.append((retrieved, relevant))
        await engine.dispose()
        return results

    return asyncio.run(_run())


class TestGoldenSetRetrieval:
    def test_golden_set_is_well_formed(self):
        golden = json.loads(GOLDEN_SET_PATH.read_text(encoding="utf-8"))

        assert golden, "golden_set.json must contain at least one question"
        for item in golden:
            assert item.get("question")
            assert isinstance(item.get("relevant_arxiv_ids"), list)
            assert item["relevant_arxiv_ids"]

    def test_retrieval_quality_floors_are_met(self, rankings):
        report = evaluate_set(rankings, k=TOP_K)

        assert report.question_count == len(rankings)
        assert report.passes, (
            f"retrieval quality floors not met: "
            f"recall@{TOP_K}={report.mean_recall_at_k:.2f} "
            f"(need >= 0.5), MRR={report.mrr:.2f} (need >= 0.3)"
        )
