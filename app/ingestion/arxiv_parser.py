import re
from datetime import datetime
from typing import List, Optional
import defusedxml.ElementTree as ET

from app.schemas import PaperDTO
from app.domain.interfaces import ArxivParserProtocol

class ArxivXmlParser(ArxivParserProtocol):
    NAMESPACES = {
        'atom': 'http://www.w3.org/2005/Atom',
        'arxiv': 'http://arxiv.org/schemas/atom'
    }

    @staticmethod
    def _clean_text(text: Optional[str]) -> Optional[str]:
        """Sanitizes text by removing null bytes, collapsing whitespace, and filtering placeholders."""
        if not text:
            return None
        
        # Strip null bytes and normalize multi-character whitespace / newlines
        cleaned = text.replace('\x00', '')
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        
        # Standardize empty placeholder values to None
        if cleaned.lower() in ("", "n/a", "null", "none"):
            return None
        return cleaned

    @staticmethod
    def _parse_date(date_str: Optional[str]) -> Optional[datetime]:
        """Safely parses ISO 8601 timestamps."""
        if not date_str:
            return None
        try:
            return datetime.fromisoformat(date_str.replace('Z', '+00:00'))
        except (ValueError, TypeError):
            return None

    def parse(self, xml_content: str) -> List[PaperDTO]:
        if not xml_content or not xml_content.strip():
            return []

        # Safe parsing against XXE attacks via defusedxml
        root = ET.fromstring(xml_content)
        papers: List[PaperDTO] = []

        for entry in root.findall('atom:entry', self.NAMESPACES):
            # Safe ArXiv ID extraction
            raw_id_elem = entry.find('atom:id', self.NAMESPACES)
            raw_id = raw_id_elem.text if raw_id_elem is not None and raw_id_elem.text else ""
            arxiv_id = raw_id.split('/abs/')[-1].strip() if '/abs/' in raw_id else raw_id.strip()

            if not arxiv_id:
                continue

            # Safe Text Parsing
            title = self._clean_text(entry.findtext('atom:title', default='', namespaces=self.NAMESPACES))
            summary = self._clean_text(entry.findtext('atom:summary', default='', namespaces=self.NAMESPACES))

            # Safe Date Parsing
            pub_text = entry.findtext('atom:published', default='', namespaces=self.NAMESPACES)
            upd_text = entry.findtext('atom:updated', default='', namespaces=self.NAMESPACES)
            
            published_at = self._parse_date(pub_text)
            updated_at = self._parse_date(upd_text) or published_at

            # Skip entries missing mandatory title, summary, or publication date
            if not title or not summary or not published_at:
                continue

            # Primary Category Extraction
            primary_cat_elem = entry.find('arxiv:primary_category', self.NAMESPACES)
            primary_cat = primary_cat_elem.get('term', '').strip() if primary_cat_elem is not None else ""

            # All Categories (Deduplicated)
            categories_set = set()
            if primary_cat:
                categories_set.add(primary_cat)
            for cat in entry.findall('atom:category', self.NAMESPACES):
                term = cat.get('term')
                if term:
                    categories_set.add(term.strip())

            # Authors Extraction (Deduplicated within entry)
            authors_list = []
            seen_authors = set()
            for author_elem in entry.findall('atom:author', self.NAMESPACES):
                name = self._clean_text(author_elem.findtext('atom:name', default='', namespaces=self.NAMESPACES))
                if name and name not in seen_authors:
                    seen_authors.add(name)
                    authors_list.append(name)

            # Optional Attributes (DOI & Journal Ref)
            doi = self._clean_text(entry.findtext('arxiv:doi', default=None, namespaces=self.NAMESPACES))
            journal_ref = self._clean_text(entry.findtext('arxiv:journal_ref', default=None, namespaces=self.NAMESPACES))

            papers.append(PaperDTO(
                arxiv_id=arxiv_id,
                title=title,
                summary=summary,
                published_at=published_at,
                updated_at=updated_at,
                primary_category=primary_cat or "cs.OTHER",
                categories=list(categories_set),
                authors=authors_list,
                doi=doi,
                journal_ref=journal_ref
            ))

        return papers
