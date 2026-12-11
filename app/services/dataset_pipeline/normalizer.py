import re
import unicodedata
from typing import List, Dict, Any, Optional
from .canonical_schema import CanonicalDocument, Element, ElementType, Page

class DocumentNormalizer:
    """Performs deterministic cleaning, de-hyphenation, header/footer stripping, and section context propagation."""

    @staticmethod
    def normalize_text(text: str) -> str:
        """Cleans deterministic OCR-level corruption without altering factual contents."""
        if not text:
            return ""

        # Normalize unicode characters
        normalized = unicodedata.normalize("NFKC", text)

        # De-hyphenate broken words across line endings: e.g. "distri-\nbution" -> "distribution"
        normalized = re.sub(r'(\b[a-zA-Z]{2,})-\s*\n\s*([a-zA-Z]{2,}\b)', r'\1\2', normalized)

        # Replace non-breaking spaces and irregular whitespace with standard space
        normalized = re.sub(r'[\u00A0\u2000-\u200B\u202F\u205F\u3000]', ' ', normalized)

        # Remove repeated excessive whitespace inside lines
        lines = []
        for line in normalized.splitlines():
            cleaned_line = re.sub(r'[ \t]+', ' ', line).strip()
            if cleaned_line:
                lines.append(cleaned_line)

        return "\n".join(lines)

    @classmethod
    def filter_running_headers_and_footers(cls, doc: CanonicalDocument) -> None:
        """Identifies and removes repeating headers and footers across page sequences."""
        header_candidates = {}
        footer_candidates = {}
        total_pages = len(doc.pages)

        if total_pages < 3:
            return

        for page in doc.pages:
            if not page.elements:
                continue
            # First element candidate for header
            first_text = page.elements[0].text.strip().lower()
            if len(first_text) < 100:
                header_candidates[first_text] = header_candidates.get(first_text, 0) + 1

            # Last element candidate for footer
            last_text = page.elements[-1].text.strip().lower()
            if len(last_text) < 100:
                footer_candidates[last_text] = footer_candidates.get(last_text, 0) + 1

        # Threshold: appears on more than 35% of pages
        running_headers = {k for k, v in header_candidates.items() if (v / total_pages) >= 0.35}
        running_footers = {k for k, v in footer_candidates.items() if (v / total_pages) >= 0.35}

        for page in doc.pages:
            filtered_elements = []
            for idx, elem in enumerate(page.elements):
                elem_text = elem.text.strip().lower()
                # Skip if matching detected running header or footer
                if (idx == 0 and elem_text in running_headers) or (idx == len(page.elements) - 1 and elem_text in running_footers):
                    continue
                # Also skip standalone page number elements like "Page 45" or "- 45 -"
                if re.match(r'^(page\s+\d+|-\s*\d+\s*-|\d+)$', elem_text):
                    continue
                filtered_elements.append(elem)
            page.elements = filtered_elements

    @classmethod
    def propagate_section_context(cls, doc: CanonicalDocument) -> None:
        """Traverses document in reading order and attaches section & subsection hierarchy to each element."""
        current_section: Optional[str] = None
        current_subsection: Optional[str] = None

        for page in doc.pages:
            for elem in page.elements:
                text_clean = cls.normalize_text(elem.text)
                elem.text = text_clean

                if elem.element_type == ElementType.HEADING:
                    # Detect if main section or subsection
                    if re.match(r'^(section|\bchapter|\bpart|[0-9]+\.)', text_clean, re.IGNORECASE) or len(text_clean.split()) <= 6:
                        if not current_section or re.match(r'^(section|\bchapter)', text_clean, re.IGNORECASE):
                            current_section = text_clean
                            current_subsection = None
                        else:
                            current_subsection = text_clean
                    elem.section = current_section
                    elem.subsection = current_subsection
                else:
                    elem.section = current_section
                    elem.subsection = current_subsection

    @classmethod
    def normalize_document(cls, doc: CanonicalDocument) -> CanonicalDocument:
        """Full document normalization pipeline."""
        cls.filter_running_headers_and_footers(doc)
        cls.propagate_section_context(doc)
        return doc
