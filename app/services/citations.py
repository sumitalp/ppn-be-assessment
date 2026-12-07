"""Post-generation citation verification.

The RAG system prompt *asks* the model to cite retrieved papers inline, but a
prompt is not a guarantee: the model can still emit an arXiv ID that was never
part of the retrieved context. This module extracts bracketed arXiv citations
from a generated answer and validates them against the IDs that actually
grounded the response, producing a sanitized answer with hallucinated
citations stripped and reported (see INTERVIEW_QUESTIONS.md Q15/Q16).
"""

import re
from dataclasses import dataclass, field

# Bracketed arXiv identifiers, e.g. [2101.00001v1] or [2405.12345v2].
ARXIV_CITATION_RE = re.compile(r"\[(\d{4}\.\d{4,5}(?:v\d+)?)\]")

_VERSION_RE = re.compile(r"v\d+$")


def normalize_arxiv_id(arxiv_id: str) -> str:
    """Strips the trailing version so '2101.00001v1' matches '2101.00001'."""
    return _VERSION_RE.sub("", arxiv_id)


def extract_citations(answer: str) -> list[str]:
    """Returns every bracketed arXiv ID cited in the answer, in order."""
    return ARXIV_CITATION_RE.findall(answer)


@dataclass(frozen=True)
class CitationCheck:
    """Result of verifying an answer's citations against retrieved papers."""

    is_valid: bool
    invalid: list[str] = field(default_factory=list)
    sanitized_answer: str = ""


def verify_citations(answer: str, retrieved_ids: list[str]) -> CitationCheck:
    """Validates that every citation in ``answer`` maps to a retrieved paper.

    Version suffixes are tolerated on either side: the model may cite
    '2101.00001' while the corpus stores '2101.00001v1'. Invalid citations are
    stripped from the sanitized answer and reported once each.
    """
    retrieved = set(retrieved_ids) | {normalize_arxiv_id(i) for i in retrieved_ids}

    invalid: list[str] = []
    sanitized = answer
    # dict.fromkeys dedupes while preserving first-appearance order.
    for cited in dict.fromkeys(extract_citations(answer)):
        if cited in retrieved or normalize_arxiv_id(cited) in retrieved:
            continue
        invalid.append(cited)
        sanitized = sanitized.replace(f"[{cited}]", "")

    return CitationCheck(
        is_valid=not invalid,
        invalid=invalid,
        sanitized_answer=sanitized,
    )
