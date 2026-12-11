import os
import time
import logging
import PyPDF2
from typing import Dict, Any, Optional

from .cache_manager import CacheManager
from .markdown_converter import MarkdownConverter
from .paddle_processor import PaddleOCRStructureProcessor

logger = logging.getLogger(__name__)

def detect_pdf_type(pdf_path: str) -> Dict[str, Any]:
    """Detects whether a PDF contains usable selectable text or is scanned / image-heavy."""
    total_pages = 0
    pages_with_text = 0
    total_chars = 0

    try:
        with open(pdf_path, 'rb') as f:
            reader = PyPDF2.PdfReader(f)
            total_pages = len(reader.pages)
            for page in reader.pages:
                text = (page.extract_text() or "").strip()
                if len(text) > 40:
                    pages_with_text += 1
                total_chars += len(text)
    except Exception as e:
        logger.warning(f"PyPDF2 error during type detection on {pdf_path}: {e}")

    avg_chars_per_page = (total_chars / total_pages) if total_pages > 0 else 0
    is_scanned = total_pages > 0 and (pages_with_text / total_pages < 0.4 or avg_chars_per_page < 100)

    return {
        "total_pages": total_pages,
        "pages_with_text": pages_with_text,
        "avg_chars_per_page": round(avg_chars_per_page, 2),
        "is_scanned": is_scanned,
        "suggests_ocr": is_scanned
    }

class DocumentPipeline:
    """Orchestrates PDF processing, type detection, PaddleOCR/PPStructure OCR, Markdown conversion, and caching."""

    def __init__(
        self,
        cache_dir: str = "instance/ocr_cache",
        enable_ocr: bool = True,
        force_ocr: bool = False,
        ocr_engine: str = "paddleocr",
        ocr_device: str = "cpu"
    ):
        self.cache_manager = CacheManager(cache_dir)
        self.enable_ocr = enable_ocr
        self.force_ocr = force_ocr
        self.ocr_engine = ocr_engine
        self.ocr_device = ocr_device
        self.processor = PaddleOCRStructureProcessor(device=self.ocr_device)

    def _native_text_extraction(self, pdf_path: str) -> Dict[str, Any]:
        """Fast fallback text extraction preserving page boundaries."""
        source_file = os.path.basename(pdf_path)
        pages_out = []
        total_blocks = 0

        try:
            with open(pdf_path, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                for idx, page in enumerate(reader.pages):
                    page_num = idx + 1
                    raw_text = (page.extract_text() or "").strip()
                    elements = []

                    if raw_text:
                        total_blocks += 1
                        elements.append({
                            "type": "paragraph",
                            "text": raw_text,
                            "page_number": page_num
                        })

                    pages_out.append({
                        "page_number": page_num,
                        "elements": elements
                    })
        except Exception as e:
            logger.error(f"Native extraction error on {pdf_path}: {e}")

        return {
            "source_file": source_file,
            "pages": pages_out,
            "engine_used": "PyPDF2_native",
            "tables_count": 0,
            "blocks_count": total_blocks
        }

    def process(self, pdf_path: str) -> Dict[str, Any]:
        start_time = time.time()
        file_hash = self.cache_manager.compute_file_hash(pdf_path)

        # 1. Check idempotent cache
        cached_result = self.cache_manager.get_cached_result(file_hash)
        if cached_result:
            logger.info(f"Reusing cached OCR artifacts for file hash {file_hash}")
            return cached_result

        # 2. PDF type detection
        type_info = detect_pdf_type(pdf_path)
        use_ocr = self.enable_ocr and (self.force_ocr or type_info["suggests_ocr"])

        # 3. Processing layer selection
        if use_ocr:
            logger.info(f"Running PaddleOCR + PP-StructureV3 on {pdf_path} (scanned={type_info['is_scanned']}, force={self.force_ocr})")
            structured_doc = self.processor.process_pdf(pdf_path)
            # If paddle processor returned empty pages e.g. due to missing native renderer, fall back gracefully
            if not structured_doc.get("pages"):
                structured_doc = self._native_text_extraction(pdf_path)
        else:
            logger.info(f"Running fast native text extraction on {pdf_path}")
            structured_doc = self._native_text_extraction(pdf_path)

        # 4. Generate RAG-optimized Markdown representation
        markdown_text = MarkdownConverter.convert_structured_doc_to_markdown(structured_doc)

        elapsed = round(time.time() - start_time, 2)
        total_pages = type_info.get("total_pages") or len(structured_doc.get("pages", []))
        report = {
            "document": os.path.basename(pdf_path),
            "file_hash": file_hash,
            "pages_total": total_pages,
            "pages_processed": len(structured_doc.get("pages", [])),
            "pages_failed": 0,
            "tables_detected": structured_doc.get("tables_count", 0),
            "text_blocks_detected": structured_doc.get("blocks_count", 0),
            "processing_time_seconds": elapsed,
            "ocr_used": use_ocr,
            "processor": structured_doc.get("engine_used", "native"),
            "status": "completed"
        }

        # 5. Save cache artifacts idempotently
        self.cache_manager.save_cache(file_hash, structured_doc, markdown_text, report)

        return {
            "structured_doc": structured_doc,
            "markdown": markdown_text,
            "report": report,
            "cached": False
        }

def process_pdf_document(pdf_path: str, config_obj=None) -> Dict[str, Any]:
    """Helper entrypoint to process PDF using application configuration."""
    cache_dir = getattr(config_obj, 'OCR_CACHE_DIR', 'instance/ocr_cache') if config_obj else 'instance/ocr_cache'
    enable_ocr = getattr(config_obj, 'ENABLE_DOCUMENT_OCR', True) if config_obj else True
    force_ocr = getattr(config_obj, 'FORCE_OCR', False) if config_obj else False
    ocr_engine = getattr(config_obj, 'OCR_ENGINE', 'paddleocr') if config_obj else 'paddleocr'
    ocr_device = getattr(config_obj, 'OCR_DEVICE', 'cpu') if config_obj else 'cpu'

    pipeline = DocumentPipeline(
        cache_dir=cache_dir,
        enable_ocr=enable_ocr,
        force_ocr=force_ocr,
        ocr_engine=ocr_engine,
        ocr_device=ocr_device
    )
    return pipeline.process(pdf_path)
