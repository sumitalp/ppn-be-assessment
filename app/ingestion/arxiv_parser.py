import re
from datetime import datetime

import defusedxml.ElementTree as ET

from app.domain.interfaces import ArxivParserProtocol
from app.schemas import PaperDTO


class ArxivXmlParser(ArxivParserProtocol):
    NAMESPACES = {
        "atom": "http://www.w3.org/2005/Atom",
        "arxiv": "http://arxiv.org/schemas/atom",
    }

    @staticmethod
    def _clean_text(text: str | None) -> str | None:
        """Sanitizes text by removing null bytes, collapsing whitespace,
        and filtering placeholders."""
        if not text:
            return None

        cleaned = text.replace("\x00", "")
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        if cleaned.lower() in ("", "n/a", "null", "none"):
            return None
        return cleaned

    @staticmethod
    def _parse_date(date_str: str | None) -> datetime | None:
        if not date_str:
            return None
        try:
            return datetime.fromisoformat(date_str.replace("Z", "+00:00"))
        except (ValueError, TypeError):
            return None

    def parse(self, xml_content: str) -> list[PaperDTO]:
        if not xml_content or not xml_content.strip():
            return []

        root = ET.fromstring(xml_content)
        papers: list[PaperDTO] = []

        for entry in root.findall("atom:entry", self.NAMESPACES):
            raw_id_elem = entry.find("atom:id", self.NAMESPACES)
            raw_id = (
                raw_id_elem.text if raw_id_elem is not None and raw_id_elem.text else ""
            )
            arxiv_id = (
                raw_id.split("/abs/")[-1].strip()
                if "/abs/" in raw_id
                else raw_id.strip()
            )

            if not arxiv_id:
                continue

            title = self._clean_text(
                entry.findtext("atom:title", default="", namespaces=self.NAMESPACES)
            )
            summary = self._clean_text(
                entry.findtext("atom:summary", default="", namespaces=self.NAMESPACES)
            )

            pub_text = entry.findtext(
                "atom:published", default="", namespaces=self.NAMESPACES
            )
            upd_text = entry.findtext(
                "atom:updated", default="", namespaces=self.NAMESPACES
            )

            published_at = self._parse_date(pub_text)
            updated_at = self._parse_date(upd_text) or published_at

            if not title or not summary or not published_at:
                continue

            primary_cat_elem = entry.find("arxiv:primary_category", self.NAMESPACES)
            primary_cat = (
                primary_cat_elem.get("term", "").strip()
                if primary_cat_elem is not None
                else ""
            )

            categories_set = set()
            if primary_cat:
                categories_set.add(primary_cat)
            for cat in entry.findall("atom:category", self.NAMESPACES):
                term = cat.get("term")
                if term:
                    categories_set.add(term.strip())

            authors_list = []
            seen_authors = set()
            for author_elem in entry.findall("atom:author", self.NAMESPACES):
                name = self._clean_text(
                    author_elem.findtext(
                        "atom:name", default="", namespaces=self.NAMESPACES
                    )
                )
                if name and name not in seen_authors:
                    seen_authors.add(name)
                    authors_list.append(name)

            doi = self._clean_text(
                entry.findtext("arxiv:doi", default=None, namespaces=self.NAMESPACES)
            )
            journal_ref = self._clean_text(
                entry.findtext(
                    "arxiv:journal_ref", default=None, namespaces=self.NAMESPACES
                )
            )

            papers.append(
                PaperDTO(
                    arxiv_id=arxiv_id,
                    title=title,
                    summary=summary,
                    published_at=published_at,
                    updated_at=updated_at,
                    primary_category=primary_cat or "cs.OTHER",
                    categories=list(categories_set),
                    authors=authors_list,
                    doi=doi,
                    journal_ref=journal_ref,
                )
            )

        return papers
