import os
import json
import pytest
from app.services.document_processing.cache_manager import CacheManager
from app.services.document_processing.markdown_converter import MarkdownConverter
from app.services.document_processing.pipeline import DocumentPipeline, detect_pdf_type
from app.utils import extract_text, process_book
from app.models import Book, db

def test_cache_manager(tmp_path):
    cache_dir = str(tmp_path / "ocr_cache")
    cm = CacheManager(cache_dir)

    dummy_file = str(tmp_path / "sample.pdf")
    with open(dummy_file, "wb") as f:
        f.write(b"%PDF-1.4 test document content for sha256 hash verification")

    file_hash = cm.compute_file_hash(dummy_file)
    assert len(file_hash) == 64
    assert not cm.is_cached(file_hash)

    structured_doc = {
        "source_file": "sample.pdf",
        "pages": [{"page_number": 1, "elements": [{"type": "paragraph", "text": "Hello world"}]}]
    }
    markdown_text = "# sample.pdf\n\n[Page 1]\nHello world"
    report = {"status": "completed", "pages_processed": 1}

    saved_dir = cm.save_cache(file_hash, structured_doc, markdown_text, report)
    assert os.path.exists(saved_dir)
    assert cm.is_cached(file_hash)

    cached_res = cm.get_cached_result(file_hash)
    assert cached_res is not None
    assert cached_res["structured_doc"]["source_file"] == "sample.pdf"
    assert "Hello world" in cached_res["markdown"]
    assert cached_res["report"]["status"] == "completed"

def test_markdown_converter():
    table_data = [
        ["Year", "Coal Production (MT)", "Growth (%)"],
        ["2023-24", "780.5", "+8.2%"],
        ["2024-25", "840.1", "+7.6%"]
    ]
    md_table = MarkdownConverter.format_table_to_markdown(table_data, title="Table 3.1 Coal Production")
    assert "| Year | Coal Production (MT) | Growth (%) |" in md_table
    assert "| 2023-24 | 780.5 | +8.2% |" in md_table
    assert "### Table 3.1 Coal Production" in md_table

    structured_doc = {
        "source_file": "report.pdf",
        "pages": [
            {
                "page_number": 1,
                "elements": [
                    {"type": "heading", "level": 1, "text": "Executive Summary"},
                    {"type": "paragraph", "text": "This is paragraph text on page 1."}
                ]
            },
            {
                "page_number": 2,
                "elements": [
                    {"type": "table", "table_title": "Production Table", "table_data": table_data}
                ]
            }
        ]
    }
    full_md = MarkdownConverter.convert_structured_doc_to_markdown(structured_doc)
    assert "# report.pdf" in full_md
    assert "[Page 1]" in full_md
    assert "# Executive Summary" in full_md
    assert "[Page 2]" in full_md
    assert "| Year | Coal Production (MT) |" in full_md

def test_document_pipeline_native_processing(tmp_path):
    cache_dir = str(tmp_path / "ocr_cache")
    pipeline = DocumentPipeline(cache_dir=cache_dir, enable_ocr=False)

    # Create dummy text PDF path
    pdf_path = str(tmp_path / "test_doc.pdf")
    with open(pdf_path, "wb") as f:
        f.write(b"%PDF-1.4 dummy pdf bytes")

    result = pipeline.process(pdf_path)
    assert "structured_doc" in result
    assert "markdown" in result
    assert "report" in result
    assert result["report"]["status"] == "completed"
