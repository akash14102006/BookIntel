import os
import time
import logging
from enum import Enum
from typing import Dict, Any, List, Optional, Callable
from .canonical_schema import PageClassification

logger = logging.getLogger(__name__)

class OCRPolicy(str, Enum):
    AUTO = "AUTO"
    FORCE = "FORCE"
    DISABLE = "DISABLE"

class PDFAnalyzer:
    """Analyzes PDF structure and page quality to determine OCR policy and classification."""

    def __init__(self, policy: OCRPolicy = OCRPolicy.AUTO, min_chars_per_page: int = 80):
        self.policy = policy
        self.min_chars_per_page = min_chars_per_page

    def analyze_pdf(
        self,
        pdf_path: str,
        doc_id: Optional[str] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> Dict[str, Any]:
        """Analyzes all pages in the PDF using fast streaming PyMuPDF with heartbeat logging."""
        page_reports: List[Dict[str, Any]] = []
        total_pages = 0
        t_start = time.time()
        doc_label = doc_id or os.path.basename(pdf_path)

        # 1. Primary fast PyMuPDF execution
        pymupdf_success = False
        try:
            import pymupdf
            doc = pymupdf.open(pdf_path)
            total_pages = len(doc)
            logger.info(f"[PDF_ANALYSIS] document={doc_label} starting analysis of {total_pages} pages via PyMuPDF")

            for idx in range(total_pages):
                page_num = idx + 1
                page = doc[idx]
                raw_text = (page.get_text() or "").strip()
                char_count = len(raw_text)
                word_count = len(raw_text.split())

                try:
                    images = page.get_images()
                    has_images = len(images) > 0
                except Exception:
                    has_images = False

                # Classification
                if char_count >= self.min_chars_per_page and not has_images:
                    classification = PageClassification.TEXT_NATIVE
                elif char_count >= self.min_chars_per_page and has_images:
                    classification = PageClassification.MIXED
                elif char_count < self.min_chars_per_page and has_images:
                    classification = PageClassification.SCANNED
                else:
                    classification = PageClassification.LOW_QUALITY

                # OCR policy resolution
                if self.policy == OCRPolicy.FORCE:
                    should_ocr = True
                elif self.policy == OCRPolicy.DISABLE:
                    should_ocr = False
                else:  # AUTO
                    # Native text first: if meaningful text exists, use it! Only OCR if text layer is missing/insufficient
                    should_ocr = classification in [
                        PageClassification.SCANNED,
                        PageClassification.LOW_QUALITY
                    ]

                page_reports.append({
                    "page_number": page_num,
                    "char_count": char_count,
                    "word_count": word_count,
                    "has_images": has_images,
                    "classification": classification,
                    "should_ocr": should_ocr
                })

                # Page-level heartbeat: every 25 pages or on first/last page
                if page_num == 1 or page_num % 25 == 0 or page_num == total_pages:
                    elapsed = round(time.time() - t_start, 1)
                    logger.info(f"[PDF_ANALYSIS] document={doc_label} page={page_num}/{total_pages} elapsed={elapsed}s")
                    if progress_callback:
                        progress_callback(page_num, total_pages)

            doc.close()
            pymupdf_success = True
        except Exception as e:
            logger.warning(f"PyMuPDF analysis encountered error on {pdf_path}: {e}. Falling back to PyPDF2.")

        # 2. Fallback to PyPDF2 only if PyMuPDF failed
        if not pymupdf_success:
            import PyPDF2
            try:
                with open(pdf_path, 'rb') as f:
                    reader = PyPDF2.PdfReader(f)
                    total_pages = len(reader.pages)

                    for idx, page in enumerate(reader.pages):
                        page_num = idx + 1
                        raw_text = (page.extract_text() or "").strip()
                        char_count = len(raw_text)
                        word_count = len(raw_text.split())

                        has_images = False
                        try:
                            if "/XObject" in page.get("/Resources", {}):
                                x_objs = page["/Resources"]["/XObject"].get_object()
                                for obj in x_objs:
                                    if x_objs[obj].get("/Subtype") == "/Image":
                                        has_images = True
                                        break
                        except Exception:
                            pass

                        if char_count >= self.min_chars_per_page and not has_images:
                            classification = PageClassification.TEXT_NATIVE
                        elif char_count >= self.min_chars_per_page and has_images:
                            classification = PageClassification.MIXED
                        elif char_count < self.min_chars_per_page and has_images:
                            classification = PageClassification.SCANNED
                        else:
                            classification = PageClassification.LOW_QUALITY

                        if self.policy == OCRPolicy.FORCE:
                            should_ocr = True
                        elif self.policy == OCRPolicy.DISABLE:
                            should_ocr = False
                        else:
                            should_ocr = classification in [
                                PageClassification.SCANNED,
                                PageClassification.LOW_QUALITY
                            ]

                        page_reports.append({
                            "page_number": page_num,
                            "char_count": char_count,
                            "word_count": word_count,
                            "has_images": has_images,
                            "classification": classification,
                            "should_ocr": should_ocr
                        })

                        if page_num == 1 or page_num % 25 == 0 or page_num == total_pages:
                            elapsed = round(time.time() - t_start, 1)
                            logger.info(f"[PDF_ANALYSIS] document={doc_label} page={page_num}/{total_pages} elapsed={elapsed}s")
                            if progress_callback:
                                progress_callback(page_num, total_pages)
            except Exception as e:
                logger.error(f"Error analyzing PDF {pdf_path} via PyPDF2 fallback: {e}")

        scanned_count = sum(1 for p in page_reports if p["classification"] == PageClassification.SCANNED)
        is_predominantly_scanned = total_pages > 0 and (scanned_count / total_pages) > 0.5

        return {
            "source_file": os.path.basename(pdf_path),
            "total_pages": total_pages,
            "is_predominantly_scanned": is_predominantly_scanned,
            "policy_used": self.policy.value,
            "pages": page_reports
        }

