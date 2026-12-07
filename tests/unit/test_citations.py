"""Unit tests for app.services.citations (post-generation citation checks)."""

from app.services.citations import (
    extract_citations,
    normalize_arxiv_id,
    verify_citations,
)


class TestNormalizeArxivId:
    def test_version_suffix_is_stripped(self):
        assert normalize_arxiv_id("2101.00001v3") == "2101.00001"

    def test_id_without_version_is_unchanged(self):
        assert normalize_arxiv_id("2101.00001") == "2101.00001"


class TestExtractCitations:
    def test_extracts_bracketed_ids_in_order(self):
        answer = "A [2101.00001v1] then [2405.12345v2]."
        assert extract_citations(answer) == ["2101.00001v1", "2405.12345v2"]

    def test_ignores_non_arxiv_brackets(self):
        assert extract_citations("see [12] and [note]") == []

    def test_no_citations_in_plain_answer(self):
        assert extract_citations("plain answer") == []


class TestVerifyCitations:
    def test_valid_citation_passes_unchanged(self):
        check = verify_citations("Uses [2101.00001v1].", ["2101.00001v1"])

        assert check.is_valid
        assert check.invalid == []
        assert check.sanitized_answer == "Uses [2101.00001v1]."

    def test_unknown_citation_is_flagged_and_stripped(self):
        check = verify_citations(
            "Grounded [2101.00001] plus invented [9999.99999v1].",
            ["2101.00001v1"],
        )

        assert not check.is_valid
        assert check.invalid == ["9999.99999v1"]
        assert "[9999.99999v1]" not in check.sanitized_answer
        assert "[2101.00001]" in check.sanitized_answer

    def test_version_suffix_mismatch_is_tolerated(self):
        check = verify_citations("Cites [2101.00001].", ["2101.00001v1"])

        assert check.is_valid

    def test_duplicate_invalid_citations_are_reported_once(self):
        check = verify_citations(
            "X [9999.99999v1] and again [9999.99999v1].", ["2101.00001v1"]
        )

        assert check.invalid == ["9999.99999v1"]

    def test_empty_answer_is_valid(self):
        check = verify_citations("", ["2101.00001v1"])

        assert check.is_valid
        assert check.sanitized_answer == ""

    def test_empty_retrieved_list_rejects_everything(self):
        check = verify_citations("Cites [2101.00001v1].", [])

        assert not check.is_valid
        assert check.sanitized_answer == "Cites ."
