"""Retrieval-quality metrics ("RAG without eval is vibes" — Q16 remediation).

Pure functions with no I/O so they can be unit-tested hermetically and reused
by both the pytest golden-set gate (tests/eval/) and the ``evaluate-retrieval``
CLI command for live runs against a real database.
"""

from dataclasses import dataclass

from app.services.citations import extract_citations, normalize_arxiv_id


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Fraction of relevant papers found in the top-k results."""
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Fraction of top-k results that are relevant."""
    top_k = retrieved[:k]
    if not top_k:
        return 0.0
    return len(set(top_k) & relevant) / len(top_k)


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    """1/rank of the first relevant result (0 when nothing relevant is retrieved)."""
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(rankings: list[tuple[list[str], set[str]]]) -> float:
    """Mean of reciprocal ranks across a set of queries."""
    if not rankings:
        return 0.0
    return sum(reciprocal_rank(r, rel) for r, rel in rankings) / len(rankings)


def citation_coverage(answer: str, retrieved_ids: list[str]) -> float:
    """Fraction of citations in the answer that map to retrieved papers.

    An answer that cites nothing scores 1.0: there is nothing to verify.
    """
    citations = extract_citations(answer)
    if not citations:
        return 1.0
    retrieved = set(retrieved_ids) | {normalize_arxiv_id(i) for i in retrieved_ids}
    valid = sum(
        1
        for cited in citations
        if cited in retrieved or normalize_arxiv_id(cited) in retrieved
    )
    return valid / len(citations)


@dataclass(frozen=True)
class EvalReport:
    """Aggregated retrieval metrics over a golden question set."""

    question_count: int
    mean_recall_at_k: float
    mean_precision_at_k: float
    mrr: float

    @property
    def passes(self) -> bool:
        """CI gate: minimum quality floors for the golden set."""
        return self.mean_recall_at_k >= 0.5 and self.mrr >= 0.3


def evaluate_set(rankings: list[tuple[list[str], set[str]]], k: int) -> EvalReport:
    """Aggregates recall@k / precision@k / MRR over a set of query rankings."""
    if not rankings:
        return EvalReport(
            question_count=0, mean_recall_at_k=0.0, mean_precision_at_k=0.0, mrr=0.0
        )
    recalls = [recall_at_k(retrieved, relevant, k) for retrieved, relevant in rankings]
    precisions = [
        precision_at_k(retrieved, relevant, k) for retrieved, relevant in rankings
    ]
    return EvalReport(
        question_count=len(rankings),
        mean_recall_at_k=sum(recalls) / len(recalls),
        mean_precision_at_k=sum(precisions) / len(precisions),
        mrr=mean_reciprocal_rank(rankings),
    )
