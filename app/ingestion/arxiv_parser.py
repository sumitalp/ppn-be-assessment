import xml.etree.ElementTree as ET
from typing import List
from datetime import datetime
from app.schemas import PaperDTO
from app.domain.interfaces import ArxivParserProtocol

class ArxivXmlParser(ArxivParserProtocol):
    NAMESPACES = {
        'atom': 'http://www.w3.org/2005/Atom',
        'arxiv': 'http://arxiv.org/schemas/atom'
    }

    def parse(self, xml_content: str) -> List[PaperDTO]:
        root = ET.fromstring(xml_content)
        papers = []

        for entry in root.findall('atom:entry', self.NAMESPACES):
            raw_id = entry.find('atom:id', self.NAMESPACES).text
            arxiv_id = raw_id.split('/abs/')[-1]

            title = entry.find('atom:title', self.NAMESPACES).text.strip().replace('\n', ' ')
            summary = entry.find('atom:summary', self.NAMESPACES).text.strip().replace('\n', ' ')
            
            pub_text = entry.find('atom:published', self.NAMESPACES).text
            upd_text = entry.find('atom:updated', self.NAMESPACES).text
            published_at = datetime.fromisoformat(pub_text.replace('Z', '+00:00'))
            updated_at = datetime.fromisoformat(upd_text.replace('Z', '+00:00'))

            primary_cat_elem = entry.find('arxiv:primary_category', self.NAMESPACES)
            primary_cat = primary_cat_elem.attrib['term'] if primary_cat_elem is not None else ""

            categories = [cat.attrib['term'] for cat in entry.findall('atom:category', self.NAMESPACES)]
            authors = [a.find('atom:name', self.NAMESPACES).text.strip() for a in entry.findall('atom:author', self.NAMESPACES)]

            doi_elem = entry.find('arxiv:doi', self.NAMESPACES)
            journal_elem = entry.find('arxiv:journal_ref', self.NAMESPACES)

            papers.append(PaperDTO(
                arxiv_id=arxiv_id,
                title=title,
                summary=summary,
                published_at=published_at,
                updated_at=updated_at,
                primary_category=primary_cat,
                categories=categories,
                authors=authors,
                doi=doi_elem.text if doi_elem is not None else None,
                journal_ref=journal_elem.text if journal_elem is not None else None
            ))

        return papers
