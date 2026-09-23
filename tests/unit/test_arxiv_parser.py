"""Unit tests for app.ingestion.arxiv_parser.ArxivXmlParser (fully offline)."""

from datetime import UTC, datetime

import pytest
from defusedxml import DefusedXmlException

from app.ingestion.arxiv_parser import ArxivXmlParser


@pytest.fixture
def parser() -> ArxivXmlParser:
    return ArxivXmlParser()


class TestParseEmptyInput:
    def test_empty_string_returns_empty_list(self, parser):
        assert parser.parse("") == []

    def test_none_returns_empty_list(self, parser):
        assert parser.parse(None) == []

    def test_whitespace_only_returns_empty_list(self, parser):
        assert parser.parse("   \n\t  ") == []


class TestValidEntries:
    def test_full_valid_entry_maps_all_fields(self, parser, valid_atom_xml):
        papers = parser.parse(valid_atom_xml)

        assert len(papers) == 1
        paper = papers[0]
        assert paper.arxiv_id == "2101.00001v1"
        assert paper.title == "A Great Paper"
        assert paper.summary == "An abstract."
        assert paper.published_at == datetime(2021, 1, 1, 12, 30, tzinfo=UTC)
        assert paper.updated_at == datetime(2021, 1, 2, 8, 0, tzinfo=UTC)
        assert paper.primary_category == "cs.AI"
        assert paper.authors == ["Alice", "Bob"]
        assert paper.doi == "10.1000/xyz123"
        assert paper.journal_ref == "Nature 2021"

    def test_multiple_entries_are_all_parsed(self, parser, make_atom_entry, wrap_feed):
        xml = wrap_feed(make_atom_entry() + make_atom_entry() + make_atom_entry())
        assert len(parser.parse(xml)) == 3

    def test_arxiv_id_extracted_from_abs_url(self, parser, make_atom_entry, wrap_feed):
        xml = wrap_feed(make_atom_entry(entry_id="http://arxiv.org/abs/2405.12345v2"))
        assert parser.parse(xml)[0].arxiv_id == "2405.12345v2"

    def test_bare_arxiv_id_is_used_as_is(self, parser, make_atom_entry, wrap_feed):
        xml = wrap_feed(make_atom_entry(entry_id="2405.99999v1"))
        assert parser.parse(xml)[0].arxiv_id == "2405.99999v1"

    def test_z_suffixed_dates_are_parsed_as_utc(
        self, parser, make_atom_entry, wrap_feed
    ):
        xml = wrap_feed(make_atom_entry())
        paper = parser.parse(xml)[0]
        assert paper.published_at.utcoffset().total_seconds() == 0
        assert paper.published_at.year == 2021


class TestEntrySkippingRules:
    def test_entry_without_id_is_skipped(self, parser, make_atom_entry, wrap_feed):
        assert parser.parse(wrap_feed(make_atom_entry(entry_id=None))) == []

    def test_entry_missing_title_is_skipped(self, parser, make_atom_entry, wrap_feed):
        assert parser.parse(wrap_feed(make_atom_entry(title=None))) == []

    def test_entry_missing_summary_is_skipped(self, parser, make_atom_entry, wrap_feed):
        assert parser.parse(wrap_feed(make_atom_entry(summary=None))) == []

    def test_entry_missing_published_is_skipped(
        self, parser, make_atom_entry, wrap_feed
    ):
        assert parser.parse(wrap_feed(make_atom_entry(published=None))) == []

    def test_malformed_published_date_is_skipped(
        self, parser, make_atom_entry, wrap_feed
    ):
        xml = wrap_feed(make_atom_entry(published="not-a-timestamp"))
        assert parser.parse(xml) == []

    def test_valid_entry_next_to_invalid_one_is_kept(
        self, parser, make_atom_entry, wrap_feed
    ):
        xml = wrap_feed(make_atom_entry(title=None) + make_atom_entry())
        papers = parser.parse(xml)
        assert len(papers) == 1
        assert papers[0].title == "A Great Paper"


class TestOptionalFieldFallbacks:
    def test_missing_updated_falls_back_to_published(
        self, parser, make_atom_entry, wrap_feed
    ):
        xml = wrap_feed(make_atom_entry(updated=None))
        paper = parser.parse(xml)[0]
        assert paper.updated_at == paper.published_at

    def test_missing_primary_category_defaults_to_cs_other(
        self, parser, make_atom_entry, wrap_feed
    ):
        xml = wrap_feed(make_atom_entry(primary_category=None))
        paper = parser.parse(xml)[0]
        assert paper.primary_category == "cs.OTHER"

    def test_missing_doi_and_journal_ref_are_none(
        self, parser, make_atom_entry, wrap_feed
    ):
        xml = wrap_feed(make_atom_entry(doi=None, journal_ref=None))
        paper = parser.parse(xml)[0]
        assert paper.doi is None
        assert paper.journal_ref is None


class TestDeduplication:
    def test_categories_are_deduplicated(self, parser, make_atom_entry, wrap_feed):
        xml = wrap_feed(
            make_atom_entry(
                categories=("cs.AI", "cs.AI", "cs.LG"), primary_category="cs.AI"
            )
        )
        assert set(parser.parse(xml)[0].categories) == {"cs.AI", "cs.LG"}

    def test_authors_are_deduplicated(self, parser, make_atom_entry, wrap_feed):
        xml = wrap_feed(make_atom_entry(authors=("Alice", "Bob", "Alice")))
        assert parser.parse(xml)[0].authors == ["Alice", "Bob"]

    def test_placeholder_author_names_are_skipped(
        self, parser, make_atom_entry, wrap_feed
    ):
        xml = wrap_feed(make_atom_entry(authors=("Alice", "n/a", "none", "null")))
        assert parser.parse(xml)[0].authors == ["Alice"]


class TestTextSanitization:
    def test_null_bytes_removed_and_whitespace_collapsed(self, parser):
        # Null bytes are stripped at character level, then whitespace collapses.
        assert parser._clean_text("a\x00b   \n  c") == "ab c"

    @pytest.mark.parametrize("placeholder", ["n/a", "null", "none", "N/A"])
    def test_placeholder_values_become_none(self, parser, placeholder):
        assert parser._clean_text(placeholder) is None

    @pytest.mark.parametrize("empty", [None, "", "   "])
    def test_none_and_blank_strings_return_none(self, parser, empty):
        assert parser._clean_text(empty) is None

    def test_title_whitespace_is_collapsed_through_parse(
        self, parser, make_atom_entry, wrap_feed
    ):
        xml = wrap_feed(make_atom_entry(title="  A \n Great   Paper  "))
        assert parser.parse(xml)[0].title == "A Great Paper"


class TestSecurity:
    def test_xxe_payload_is_blocked_by_defusedxml(self, parser):
        xxe_payload = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            '<feed xmlns="http://www.w3.org/2005/Atom">&xxe;</feed>'
        )
        with pytest.raises(DefusedXmlException):
            parser.parse(xxe_payload)
