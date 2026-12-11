import os
import json
import pytest
from app.services.dataset_pipeline.pipeline_runner import DatasetPipelineRunner
from app.services.dataset_pipeline.table_processor import TableProcessor
from app.services.dataset_pipeline.canonical_schema import CanonicalDocument, CanonicalRecord

CMPDI_PDF = "uploads/CMPDI_Completed_RD_projects_as_on_01.08.2026.pdf"

@pytest.mark.skipif(not os.path.exists(CMPDI_PDF), reason="CMPDI PDF file not present")
def test_cmpdi_pdf_pipeline_end_to_end(tmp_path):
    output_dir = str(tmp_path / "artifacts")
    runner = DatasetPipelineRunner(output_base_dir=output_dir)
    report = runner.run_pipeline(CMPDI_PDF)

    # 1. Assert status semantics
    assert report["status"] in ["SUCCESS", "SUCCESS_WITH_WARNING"]
    assert report["pages_total"] == 3
    assert report["tables_detected"] >= 1

    # 2. Assert canonical records count: should extract all 88 projects
    assert report["canonical_records"] == 88

    # 3. Assert dataset generation
    assert report["raw_candidates"] > 100
    assert report["accepted_examples"] > 100
    assert report["train_examples"] > 0
    assert report["validation_examples"] > 0
    assert report["test_examples"] > 0

    # 4. Verify physical artifact generation
    doc_dir = report["output_directory"]
    assert os.path.exists(os.path.join(doc_dir, "canonical_document.json"))
    assert os.path.exists(os.path.join(doc_dir, "canonical_document.md"))
    assert os.path.exists(os.path.join(doc_dir, "canonical_records.json"))
    assert os.path.exists(os.path.join(doc_dir, "dataset", "train.jsonl"))
    assert os.path.exists(os.path.join(doc_dir, "dataset", "validation.jsonl"))
    assert os.path.exists(os.path.join(doc_dir, "dataset", "test.jsonl"))
    assert os.path.exists(os.path.join(doc_dir, "dataset_manifest.json"))
    assert os.path.exists(os.path.join(doc_dir, "processing_report.json"))

    # 5. Verify JSONL formatting and line-by-line schema
    for split in ["train", "validation", "test"]:
        jsonl_path = os.path.join(doc_dir, "dataset", f"{split}.jsonl")
        with open(jsonl_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
            assert len(lines) > 0, f"{split}.jsonl should not be empty"
            for line_idx, line in enumerate(lines):
                record = json.loads(line)
                assert "messages" in record
                assert len(record["messages"]) >= 2
                assert record["messages"][0]["role"] == "user"
                assert record["messages"][1]["role"] == "assistant"
                assert len(record["messages"][0]["content"].strip()) > 0
                assert len(record["messages"][1]["content"].strip()) > 0
                assert "metadata" in record
                assert "record_id" in record["metadata"]

def test_text_based_row_reconstruction_fallback():
    sample_raw_text = """
    1
    Liquidation of standing pillars at W-4 Panel in Jhanjra ECL
    ECL
    CIL/R&D/1/01/97
    10.90
    Feb. 1996
    Aug. 1996
    2
    Resource survey characterisation and blending studies of low volatile coking coal
    CMPDIL
    CIL/R&D/1/03/97
    457.00
    Jul. 1997
    Sep. 2002
    """
    table_struct, records = TableProcessor.reconstruct_rows_from_text(sample_raw_text, page_number=1, doc_id="test_doc")
    assert table_struct is not None
    assert len(records) == 2
    assert records[0].serial_number == 1
    assert records[0].project_code == "CIL/R&D/1/01/97"
    assert records[0].approved_outlay == "10.90"
    assert records[1].serial_number == 2
    assert records[1].project_code == "CIL/R&D/1/03/97"

def test_empty_extraction_status_guard(tmp_path):
    output_dir = str(tmp_path / "empty_artifacts")
    runner = DatasetPipelineRunner(output_base_dir=output_dir)

    dummy_pdf = tmp_path / "empty.pdf"
    import pymupdf
    doc = pymupdf.open()
    doc.new_page()
    doc.save(str(dummy_pdf))
    doc.close()

    report = runner.run_pipeline(str(dummy_pdf))
    assert report["status"] == "EMPTY_EXTRACTION"
    assert report["canonical_records"] == 0
    assert report["accepted_examples"] == 0
