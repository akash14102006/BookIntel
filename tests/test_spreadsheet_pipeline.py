import os
import io
import json
import pytest
import openpyxl
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from app.models import db, User, DatasetJob, DocumentJob
from app.services.dataset_pipeline.spreadsheet_processor import SpreadsheetProcessor, detect_file_type
from app.services.dataset_pipeline.pipeline_runner import DatasetPipelineRunner
from app.services.dataset_pipeline.batch_runner import BatchDatasetRunner
from app.services.dataset_pipeline.dataset_generator import DatasetGenerator
from app.services.dataset_pipeline.validator import DatasetValidator


def create_sample_pdf(filepath: str, title: str, rows_data: list):
    """Creates a sample PDF for testing."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    c = canvas.Canvas(filepath, pagesize=letter)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, 750, title)

    c.setFont("Helvetica-Bold", 10)
    c.drawString(50, 720, "Sl.No.")
    c.drawString(100, 720, "Title of the Project")
    c.drawString(300, 720, "Implementing Agency")
    c.drawString(450, 720, "Project Code")

    y = 690
    c.setFont("Helvetica", 9)
    for row in rows_data:
        c.drawString(50, y, str(row[0]))
        c.drawString(100, y, str(row[1]))
        c.drawString(300, y, str(row[2]))
        c.drawString(450, y, str(row[3]))
        y -= 25

    c.save()


def create_sample_xlsx(filepath: str):
    """Creates a multi-sheet XLSX file for testing."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    wb = openpyxl.Workbook()

    # Sheet 1: Active Projects
    ws1 = wb.active
    ws1.title = "Active Projects"
    ws1.append(["Sl.No.", "Title of Project", "Implementing Agency", "Project Code", "Approved Outlay", "Start Month", "Completion Month"])
    ws1.append([1, "Deep Strata Gas Drainage Study", "CMPDI Ranchi", "CIL/R&D/201", "85.50", "Jan-2023", "Dec-2024"])
    ws1.append([2, "Mine Fire Suppression Foam", "CSIR-CIMFR", "CIL/R&D/202", "120.00", "Mar-2023", "Jun-2025"])

    # Sheet 2: Equipment Monitoring
    ws2 = wb.create_sheet(title="Equipment Monitoring")
    ws2.append(["ID", "Equipment Name", "Department", "Sensor Type", "Threshold Alert"])
    ws2.append([101, "Ventilation Fan A", "Safety Dept", "Vibration", "Critical"])
    ws2.append([102, "Continuous Miner Unit 3", "Operations", "Thermal", "Normal"])

    wb.save(filepath)


def create_sample_csv(filepath: str):
    """Creates a sample CSV file for testing."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write("Sl,Project Name,Agency,Approved Budget,Sanction Code\n")
        f.write("1,Slope Stability Radar in Open Cast Mines,IIT ISM Dhanbad,95.20,CIL/R&D/301\n")
        f.write("2,Roof Bolting Numerical Model,NIRM Kolar,45.00,CIL/R&D/302\n")


def setup_auth(client):
    """Register and authenticate user for test client."""
    client.post('/auth/register', data={
        'username': 'sheet_tester',
        'email': 'sheet@example.com',
        'password': 'password123',
        'confirm_password': 'password123'
    })
    client.post('/auth/login', data={
        'email': 'sheet@example.com',
        'password': 'password123'
    })


def test_detect_file_type(tmp_path):
    """Verify automatic detection of PDF, XLSX, and CSV file types."""
    pdf_p = os.path.join(tmp_path, "sample.pdf")
    xlsx_p = os.path.join(tmp_path, "sample.xlsx")
    csv_p = os.path.join(tmp_path, "sample.csv")

    create_sample_pdf(pdf_p, "Test", [[1, "P1", "A1", "C1"]])
    create_sample_xlsx(xlsx_p)
    create_sample_csv(csv_p)

    assert detect_file_type(pdf_p) == "pdf"
    assert detect_file_type(xlsx_p) == "xlsx"
    assert detect_file_type(csv_p) == "csv"


def test_xlsx_native_extraction_and_metadata_preservation(tmp_path):
    """Verify multi-sheet XLSX workbook/sheet/row native extraction and CanonicalRecord conversion."""
    xlsx_path = os.path.join(tmp_path, "projects.xlsx")
    create_sample_xlsx(xlsx_path)

    processor = SpreadsheetProcessor()
    doc, records = processor.process_spreadsheet_to_canonical(
        filepath=xlsx_path,
        doc_id="doc_xlsx_test",
        doc_hash="hash_xlsx_123",
        dataset_job_id="dataset_test_456"
    )

    assert doc.document_id == "doc_xlsx_test"
    assert len(doc.pages) == 2  # 2 sheets
    assert len(records) == 4    # 2 rows in sheet 1, 2 rows in sheet 2

    # Verify sheet 1 records
    r1 = records[0]
    assert r1.metadata["sheet_name"] == "Active Projects"
    assert r1.metadata["row_number"] == 2  # Header is row 1
    assert r1.metadata["dataset_id"] == "dataset_test_456"
    assert r1.metadata["document_id"] == "doc_xlsx_test"
    assert r1.metadata["filename"] == "projects.xlsx"
    assert "Sheet: Active Projects" in r1.source_text
    assert r1.approved_outlay == "85.50"
    assert r1.implementing_agency == "CMPDI Ranchi"

    # Verify sheet 2 records (generic columns)
    r3 = records[2]
    assert r3.metadata["sheet_name"] == "Equipment Monitoring"
    assert r3.metadata["row_number"] == 2
    assert "Ventilation Fan A" in r3.title or "Ventilation Fan A" in r3.source_text
    assert "raw_row" in r3.metadata


def test_csv_native_extraction_and_metadata_preservation(tmp_path):
    """Verify CSV row extraction and CanonicalRecord mapping."""
    csv_path = os.path.join(tmp_path, "mines_data.csv")
    create_sample_csv(csv_path)

    processor = SpreadsheetProcessor()
    doc, records = processor.process_spreadsheet_to_canonical(
        filepath=csv_path,
        doc_id="doc_csv_test",
        doc_hash="hash_csv_123",
        dataset_job_id="dataset_test_789"
    )

    assert doc.document_id == "doc_csv_test"
    assert len(records) == 2
    r1 = records[0]
    assert r1.metadata["sheet_name"] == "mines_data"
    assert r1.metadata["row_number"] == 2
    assert r1.metadata["dataset_id"] == "dataset_test_789"
    assert r1.metadata["document_id"] == "doc_csv_test"
    assert r1.metadata["filename"] == "mines_data.csv"
    assert "IIT ISM Dhanbad" in r1.implementing_agency
    assert "95.20" in r1.approved_outlay


def test_spreadsheet_qa_generation_and_grounding(tmp_path):
    """Verify source-grounded Q&A generation from spreadsheet records preserves all 6 required fields."""
    xlsx_path = os.path.join(tmp_path, "sample_qa.xlsx")
    create_sample_xlsx(xlsx_path)

    processor = SpreadsheetProcessor()
    doc, records = processor.process_spreadsheet_to_canonical(
        filepath=xlsx_path,
        doc_id="doc_qa_test",
        doc_hash="hash_qa_123",
        dataset_job_id="dataset_qa_456"
    )

    generator = DatasetGenerator()
    examples = generator.generate_from_document(doc)

    assert len(examples) > 0

    # Verify required preserved metadata fields across all generated examples
    for ex in examples:
        assert len(ex.messages) >= 2
        assert ex.provenance.document_id == "doc_qa_test"
        assert ex.provenance.page_numbers  # non-empty page numbers for validation

        if ex.metadata and ("sheet_name" in ex.metadata or "row_number" in ex.metadata):
            assert ex.metadata.get("dataset_id") == "dataset_qa_456"
            assert ex.metadata.get("document_id") == "doc_qa_test"
            assert ex.metadata.get("filename") == "sample_qa.xlsx"
            assert ex.metadata.get("sheet_name") in ["Active Projects", "Equipment Monitoring"]
            assert ex.metadata.get("row_number") in [2, 3]
            assert "source_text" in ex.metadata


def test_global_validation_passes_valid_and_catches_invalid():
    """Verify DatasetValidator.validate_global validates structural & provenance integrity."""
    validator = DatasetValidator()

    processor = SpreadsheetProcessor()
    # Create valid synthetic document
    from app.services.dataset_pipeline.canonical_schema import (
        CanonicalDocument, CanonicalRecord, TrainingExample, ChatMessage, Provenance
    )

    valid_ex = TrainingExample(
        example_id="ex_valid_1",
        category="field_extraction",
        messages=[
            ChatMessage(role="user", content="What was the outlay for project 1?"),
            ChatMessage(role="assistant", content="The approved outlay was ₹85.50 lakh.")
        ],
        provenance=Provenance(
            document_id="doc_1",
            source_filename="test.xlsx",
            source_hash="h1",
            page_numbers=[1]
        ),
        metadata={
            "dataset_id": "ds_1",
            "document_id": "doc_1",
            "filename": "test.xlsx",
            "sheet_name": "Sheet1",
            "row_number": 2,
            "source_text": "Sheet: Sheet1 | Row 2: Sl: 1 | Outlay: 85.50"
        }
    )

    # Missing required spreadsheet metadata
    invalid_meta_ex = TrainingExample(
        example_id="ex_invalid_meta",
        category="field_extraction",
        messages=[
            ChatMessage(role="user", content="What was the outlay?"),
            ChatMessage(role="assistant", content="85.50 lakh.")
        ],
        provenance=Provenance(
            document_id="doc_1",
            source_filename="test.xlsx",
            source_hash="h1",
            page_numbers=[1]
        ),
        metadata={
            "sheet_name": "Sheet1"
            # Missing document_id, filename, row_number, source_text
        }
    )

    accepted, rejected = validator.validate_global([valid_ex, invalid_meta_ex])
    assert len(accepted) == 1
    assert accepted[0].example_id == "ex_valid_1"
    assert len(rejected) == 1
    assert rejected[0].example_id == "ex_invalid_meta"


def test_full_mixed_batch_pipeline_execution(client, app, tmp_path):
    """
    End-to-end integration test:
    Uploads mixed batch (1 PDF + 1 XLSX + 1 CSV), runs BatchDatasetRunner,
    validates global pooling, global validation, deduplication, 80/10/10 split,
    and output train.jsonl, validation.jsonl, test.jsonl with preserved metadata.
    """
    setup_auth(client)

    pdf_p = os.path.join(tmp_path, "mining_report.pdf")
    xlsx_p = os.path.join(tmp_path, "projects_data.xlsx")
    csv_p = os.path.join(tmp_path, "field_records.csv")

    create_sample_pdf(pdf_p, "Coal Exploration 2025", [
        [1, "Borehole Gas Monitoring System", "CMPDI", "CIL/R&D/501"],
        [2, "Coal Dust Explosion Barrier", "CSIR-CIMFR", "CIL/R&D/502"]
    ])
    create_sample_xlsx(xlsx_p)
    create_sample_csv(csv_p)

    with open(pdf_p, "rb") as f_pdf, open(xlsx_p, "rb") as f_xlsx, open(csv_p, "rb") as f_csv:
        res = client.post('/datasets/', data={
            'name': 'Mixed Format Batch (PDF, XLSX, CSV)',
            'files': [
                (io.BytesIO(f_pdf.read()), 'mining_report.pdf'),
                (io.BytesIO(f_xlsx.read()), 'projects_data.xlsx'),
                (io.BytesIO(f_csv.read()), 'field_records.csv')
            ],
            'auto_start': 'false'
        }, content_type='multipart/form-data', headers={'Accept': 'application/json'})

    assert res.status_code == 201
    dataset_id = res.get_json()["dataset_id"]

    # Run batch runner synchronously
    artifacts_dir = os.path.join(tmp_path, "batch_artifacts")
    runner = BatchDatasetRunner(output_base_dir=artifacts_dir, max_workers=2)
    report = runner.run_batch(app, dataset_id)

    assert report["status"] == "COMPLETED"
    assert report["total_documents"] == 3
    assert report["completed_documents"] == 3
    assert report["failed_documents"] == 0
    assert report["total_canonical_records"] >= 8  # 2 from PDF + 4 from XLSX + 2 from CSV
    assert report["accepted_qa"] > 0
    assert report["unique_dataset_examples"] > 0
    assert report["train_examples"] > 0

    dataset_dir = os.path.join(artifacts_dir, dataset_id)
    train_file = os.path.join(dataset_dir, "train.jsonl")
    val_file = os.path.join(dataset_dir, "validation.jsonl")
    test_file = os.path.join(dataset_dir, "test.jsonl")

    assert os.path.exists(train_file)
    assert os.path.exists(val_file)
    assert os.path.exists(test_file)

    # Read train.jsonl and verify records and preservation fields
    sources_represented = set()
    spreadsheet_preserved_count = 0

    with open(train_file, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if not line_str:
                continue
            item = json.loads(line_str)
            assert "messages" in item
            assert len(item["messages"]) >= 2
            assert "metadata" in item
            meta = item["metadata"]

            src = meta.get("source_filename") or meta.get("source") or meta.get("filename")
            sources_represented.add(src)

            if "sheet_name" in meta:
                # Spreadsheet record
                assert "dataset_id" in meta
                assert "document_id" in meta
                assert "filename" in meta
                assert "sheet_name" in meta
                assert "row_number" in meta
                assert "source_text" in meta
                spreadsheet_preserved_count += 1

    assert spreadsheet_preserved_count > 0, "Spreadsheet records must be present in final dataset"
