import os
import io
import json
import pytest
import pymupdf
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from app.models import db, User, DatasetJob, DocumentJob
from app.services.dataset_pipeline.canonical_schema import (
    CanonicalDocument,
    CanonicalRecord,
    TrainingExample,
    ChatMessage,
    Provenance
)
from app.services.dataset_pipeline.deduplicator import DatasetDeduplicator
from app.services.dataset_pipeline.splitter import LeakageAwareSplitter
from app.services.dataset_pipeline.batch_runner import BatchDatasetRunner
from app.services.dataset_pipeline.dataset_generator import DatasetGenerator
from app.services.dataset_pipeline.quality_scorer import QualityScorer
from app.services.dataset_pipeline.quality_gates import QualityGateEngine


def create_simple_pdf(filepath: str, title: str, rows_data: list):
    """Creates a sample structured PDF for testing."""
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
        if y < 100:
            c.showPage()
            y = 720

    c.save()


def setup_auth_user(client):
    client.post('/auth/register', data={
        'username': 'batch_tester',
        'email': 'batch@example.com',
        'password': 'password123',
        'confirm_password': 'password123'
    })
    client.post('/auth/login', data={
        'email': 'batch@example.com',
        'password': 'password123'
    })


def test_global_deduplication_cross_document():
    """Verify that cross-document duplicate questions are detected and logged in dedup_report."""
    deduplicator = DatasetDeduplicator()

    ex1 = TrainingExample(
        example_id="ex_doc1_1",
        category="field_extraction",
        messages=[
            ChatMessage(role="user", content="What was India's total coal production in 2025?"),
            ChatMessage(role="assistant", content="Total coal production was 893 million tonnes.")
        ],
        provenance=Provenance(
            document_id="doc_001",
            source_filename="Report_2025.pdf",
            source_hash="hash1",
            page_numbers=[1]
        )
    )

    # Near-duplicate / normalized duplicate from a different document
    ex2 = TrainingExample(
        example_id="ex_doc2_1",
        category="field_extraction",
        messages=[
            ChatMessage(role="user", content="What was India's total coal production in 2025?"),
            ChatMessage(role="assistant", content="In 2025, coal production reached 893 MT.")
        ],
        provenance=Provenance(
            document_id="doc_002",
            source_filename="Annual_Review_2025.pdf",
            source_hash="hash2",
            page_numbers=[3]
        )
    )

    # Unique example
    ex3 = TrainingExample(
        example_id="ex_doc1_2",
        category="field_extraction",
        messages=[
            ChatMessage(role="user", content="Which company is the largest producer of lignite?"),
            ChatMessage(role="assistant", content="NLC India Limited is the largest producer.")
        ],
        provenance=Provenance(
            document_id="doc_001",
            source_filename="Report_2025.pdf",
            source_hash="hash1",
            page_numbers=[2]
        )
    )

    unique, report = deduplicator.global_deduplicate([ex1, ex2, ex3])
    assert len(unique) == 2
    assert report["total_input_examples"] == 3
    assert report["unique_examples"] == 2
    assert report["duplicates_removed"] == 1
    assert report["cross_document_duplicates"] == 1
    assert len(report["duplicate_items"]) == 1
    dup_item = report["duplicate_items"][0]
    assert dup_item["is_cross_document"] is True
    assert dup_item["source_document"] == "Annual_Review_2025.pdf"
    assert dup_item["duplicate_of_document"] == "Report_2025.pdf"


def test_global_leakage_safe_splitting_no_leak():
    """Verify that all questions for a given record remain strictly in the same split (no train/test leak)."""
    splitter = LeakageAwareSplitter(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42)

    examples = []
    # Create 3 questions for project 73
    for i in range(3):
        examples.append(TrainingExample(
            example_id=f"ex_73_{i}",
            category="field_extraction",
            messages=[
                ChatMessage(role="user", content=f"Question {i} for project 73"),
                ChatMessage(role="assistant", content="Answer")
            ],
            provenance=Provenance(
                document_id="doc_cmpdi",
                source_filename="CMPDI.pdf",
                source_hash="hash_cmpdi",
                page_numbers=[3]
            ),
            metadata={"record_id": "73", "document_id": "doc_cmpdi"}
        ))

    # Create 3 questions for project 88
    for i in range(3):
        examples.append(TrainingExample(
            example_id=f"ex_88_{i}",
            category="field_extraction",
            messages=[
                ChatMessage(role="user", content=f"Question {i} for project 88"),
                ChatMessage(role="assistant", content="Answer")
            ],
            provenance=Provenance(
                document_id="doc_cmpdi",
                source_filename="CMPDI.pdf",
                source_hash="hash_cmpdi",
                page_numbers=[3]
            ),
            metadata={"record_id": "88", "document_id": "doc_cmpdi"}
        ))

    # Create 3 questions for project 101 in another document
    for i in range(3):
        examples.append(TrainingExample(
            example_id=f"ex_101_{i}",
            category="field_extraction",
            messages=[
                ChatMessage(role="user", content=f"Question {i} for project 101"),
                ChatMessage(role="assistant", content="Answer")
            ],
            provenance=Provenance(
                document_id="doc_other",
                source_filename="Other.pdf",
                source_hash="hash_other",
                page_numbers=[1]
            ),
            metadata={"record_id": "101", "document_id": "doc_other"}
        ))

    train, val, test, report = splitter.global_leakage_safe_split(examples)

    # Check that for any record, all its examples are in exactly one set!
    def check_record_isolation(rec_id, dataset_name, current_set, other_sets):
        found_here = any(ex.metadata.get("record_id") == rec_id for ex in current_set)
        if found_here:
            for other_name, other_set in other_sets.items():
                found_there = any(ex.metadata.get("record_id") == rec_id for ex in other_set)
                assert not found_there, f"LEAKAGE DETECTED! Record {rec_id} found in both {dataset_name} and {other_name}"

    for r_id in ["73", "88", "101"]:
        check_record_isolation(r_id, "train", train, {"val": val, "test": test})
        check_record_isolation(r_id, "val", val, {"train": train, "test": test})
        check_record_isolation(r_id, "test", test, {"train": train, "val": val})

    assert report["leakage_groups_count"] == 3
    assert len(train) + len(val) + len(test) == len(examples)


def test_batch_upload_api_and_job_creation(client, app, tmp_path):
    """Test POST /datasets with multiple files and verifies DatasetJob & DocumentJob creation."""
    setup_auth_user(client)

    pdf1_path = os.path.join(tmp_path, "report_alpha.pdf")
    pdf2_path = os.path.join(tmp_path, "report_beta.pdf")
    create_simple_pdf(pdf1_path, "Alpha Report", [[1, "Mine Safety AI", "CIL", "CIL/R&D/01"]])
    create_simple_pdf(pdf2_path, "Beta Report", [[2, "Strata Monitoring", "CMPDI", "CIL/R&D/02"]])

    with open(pdf1_path, "rb") as f1, open(pdf2_path, "rb") as f2:
        res = client.post('/datasets/', data={
            'name': 'Test Multi Batch',
            'files': [(io.BytesIO(f1.read()), 'report_alpha.pdf'), (io.BytesIO(f2.read()), 'report_beta.pdf')],
            'auto_start': 'false'
        }, content_type='multipart/form-data', headers={'Accept': 'application/json'})

    assert res.status_code == 201
    data = res.get_json()
    assert data["ok"] is True
    dataset_id = data["dataset_id"]
    assert data["total_documents"] == 2

    with app.app_context():
        job = DatasetJob.query.get(dataset_id)
        assert job is not None
        assert job.name == 'Test Multi Batch'
        assert job.total_documents == 2
        assert len(job.documents) == 2
        doc_names = [d.filename for d in job.documents]
        assert "report_alpha.pdf" in doc_names
        assert "report_beta.pdf" in doc_names


def test_batch_runner_execution_and_master_artifacts(client, app, tmp_path):
    """Test full execution of BatchDatasetRunner on 2 documents producing valid master artifacts."""
    setup_auth_user(client)

    pdf1 = os.path.join(tmp_path, "doc1.pdf")
    pdf2 = os.path.join(tmp_path, "doc2.pdf")
    create_simple_pdf(pdf1, "Exploration 2025", [
        [1, "Deep Seam Gas Study", "CMPDI", "CIL/R&D/11"],
        [2, "CBM Extraction Tech", "IIT ISM", "CIL/R&D/12"]
    ])
    create_simple_pdf(pdf2, "Geological Survey", [
        [3, "Slope Stability Radar", "CSIR-CIMFR", "CIL/R&D/13"],
        [4, "Roof Bolting Simulation", "NIRM", "CIL/R&D/14"]
    ])

    with open(pdf1, "rb") as f1, open(pdf2, "rb") as f2:
        res = client.post('/datasets/', data={
            'name': 'Full Run Batch',
            'files': [(io.BytesIO(f1.read()), 'doc1.pdf'), (io.BytesIO(f2.read()), 'doc2.pdf')],
            'auto_start': 'false'
        }, content_type='multipart/form-data', headers={'Accept': 'application/json'})

    dataset_id = res.get_json()["dataset_id"]

    # Run batch synchronously with runner
    artifacts_dir = os.path.join(tmp_path, "batch_artifacts")
    runner = BatchDatasetRunner(output_base_dir=artifacts_dir, max_workers=2)
    report = runner.run_batch(app, dataset_id)

    assert report["status"] == "COMPLETED"
    assert report["total_documents"] == 2
    assert report["completed_documents"] == 2
    assert report["failed_documents"] == 0
    assert report["total_canonical_records"] == 4
    assert report["accepted_qa"] > 0
    assert report["unique_dataset_examples"] > 0
    assert report["train_examples"] > 0

    # Verify master artifact files
    dataset_dir = os.path.join(artifacts_dir, dataset_id)
    assert os.path.exists(os.path.join(dataset_dir, "train.jsonl"))
    assert os.path.exists(os.path.join(dataset_dir, "validation.jsonl"))
    assert os.path.exists(os.path.join(dataset_dir, "test.jsonl"))
    assert os.path.exists(os.path.join(dataset_dir, "dataset_manifest.json"))
    assert os.path.exists(os.path.join(dataset_dir, "processing_report.json"))
    assert os.path.exists(os.path.join(dataset_dir, "source_manifest.json"))
    assert os.path.exists(os.path.join(dataset_dir, "dedup_report.json"))
    assert os.path.exists(os.path.join(dataset_dir, "split_report.json"))
    assert os.path.exists(os.path.join(dataset_dir, "review.jsonl"))

    # Verify JSONL lines schema and provenance
    with open(os.path.join(dataset_dir, "train.jsonl"), "r", encoding="utf-8") as f:
        line = f.readline().strip()
        assert line
        record = json.loads(line)
        assert "messages" in record
        assert len(record["messages"]) == 2
        assert "metadata" in record
        assert "dataset_job_id" in record["metadata"]
        assert record["metadata"]["dataset_job_id"] == dataset_id
        assert "document_id" in record["metadata"]
        assert "source" in record["metadata"]
        assert "record_id" in record["metadata"]


def test_batch_partial_success_resilience(client, app, tmp_path):
    """Verify that a corrupted PDF does NOT destroy the batch: valid document succeeds with PARTIAL_SUCCESS."""
    setup_auth_user(client)

    pdf_valid = os.path.join(tmp_path, "good_doc.pdf")
    create_simple_pdf(pdf_valid, "Good Report", [
        [1, "Autonomous Haul Truck", "CMPDI", "CIL/R&D/55"]
    ])

    # Corrupt PDF (not a valid PDF format)
    corrupted_pdf_bytes = b"NOT A VALID PDF CORRUPTED HEADER AND DATA"

    with open(pdf_valid, "rb") as f1:
        res = client.post('/datasets/', data={
            'name': 'Partial Batch Test',
            'files': [
                (io.BytesIO(f1.read()), 'good_doc.pdf'),
                (io.BytesIO(corrupted_pdf_bytes), 'corrupt_doc.pdf')
            ],
            'auto_start': 'false'
        }, content_type='multipart/form-data', headers={'Accept': 'application/json'})

    dataset_id = res.get_json()["dataset_id"]

    artifacts_dir = os.path.join(tmp_path, "batch_artifacts_partial")
    runner = BatchDatasetRunner(output_base_dir=artifacts_dir, max_workers=2)
    report = runner.run_batch(app, dataset_id)

    assert report["status"] == "PARTIAL_SUCCESS"
    assert report["completed_documents"] == 1
    assert report["failed_documents"] == 1
    assert "1 of 2 documents contributed" in report["status_reason"]
    assert report["train_examples"] > 0

    with app.app_context():
        job = DatasetJob.query.get(dataset_id)
        assert job.status == "PARTIAL_SUCCESS"
        assert job.completed_documents == 1
        assert job.failed_documents == 1

        docs = DocumentJob.query.filter_by(dataset_job_id=dataset_id).all()
        statuses = {d.filename: d.status for d in docs}
        assert statuses["good_doc.pdf"] in ["COMPLETED", "SUCCESS", "SUCCESS_WITH_WARNING", "COMPLETED_WITH_WARNING"]
        assert statuses["corrupt_doc.pdf"] == "FAILED"


def test_batch_empty_dataset_protection(client, app, tmp_path):
    """Verify that if all uploaded documents fail, dataset is marked FAILED without claiming success."""
    setup_auth_user(client)

    corrupt_bytes1 = b"CORRUPTED 1"
    corrupt_bytes2 = b"CORRUPTED 2"

    res = client.post('/datasets/', data={
        'name': 'All Failed Batch',
        'files': [
            (io.BytesIO(corrupt_bytes1), 'bad1.pdf'),
            (io.BytesIO(corrupt_bytes2), 'bad2.pdf')
        ],
        'auto_start': 'false'
    }, content_type='multipart/form-data', headers={'Accept': 'application/json'})

    dataset_id = res.get_json()["dataset_id"]

    artifacts_dir = os.path.join(tmp_path, "batch_artifacts_fail")
    runner = BatchDatasetRunner(output_base_dir=artifacts_dir, max_workers=2)
    report = runner.run_batch(app, dataset_id)

    assert report["status"] == "FAILED"

    with app.app_context():
        job = DatasetJob.query.get(dataset_id)
        assert job.status == "FAILED"
        assert "No valid training examples" in job.status_reason


def test_dataset_review_and_download_endpoints(client, app, tmp_path):
    """Test human review queue Accept/Reject/Edit and artifact download endpoints."""
    setup_auth_user(client)

    pdf_path = os.path.join(tmp_path, "review_doc.pdf")
    create_simple_pdf(pdf_path, "Review Test Document", [
        [1, "Ventilation Optimization", "CMPDI", "CIL/R&D/77"]
    ])

    with open(pdf_path, "rb") as f:
        res = client.post('/datasets/', data={
            'name': 'Review Endpoint Test',
            'files': [(io.BytesIO(f.read()), 'review_doc.pdf')],
            'auto_start': 'false'
        }, content_type='multipart/form-data', headers={'Accept': 'application/json'})

    dataset_id = res.get_json()["dataset_id"]

    # Process using default base dir in current_app
    runner = BatchDatasetRunner(
        output_base_dir=os.path.join(app.root_path, '..', 'artifacts', 'datasets'),
        max_workers=1
    )
    runner.run_batch(app, dataset_id)

    # 1. Test Review GET
    res_rev = client.get(f'/datasets/{dataset_id}/review')
    assert res_rev.status_code == 200
    rev_data = res_rev.get_json()
    assert rev_data["count"] > 0
    first_ex_id = rev_data["items"][0]["example_id"]

    # 2. Test Review ACCEPT POST
    res_act = client.post(f'/datasets/{dataset_id}/review/{first_ex_id}', json={
        'action': 'ACCEPT'
    })
    assert res_act.status_code == 200
    assert res_act.get_json()["ok"] is True

    # 3. Test Review EDIT POST
    res_edit = client.post(f'/datasets/{dataset_id}/review/{first_ex_id}', json={
        'action': 'EDIT',
        'edited_answer': 'Manually corrected assistant answer.'
    })
    assert res_edit.status_code == 200
    assert res_edit.get_json()["action"] == 'EDIT'

    # 4. Test Artifact Download
    res_down = client.get(f'/datasets/{dataset_id}/download/train.jsonl')
    assert res_down.status_code == 200
    assert res_down.headers.get("Content-Disposition") is not None
    assert "train.jsonl" in res_down.headers.get("Content-Disposition")

    # 5. Test Status and Stats APIs
    res_status = client.get(f'/datasets/{dataset_id}/status')
    assert res_status.status_code == 200
    assert res_status.get_json()["status"] in ["COMPLETED", "SUCCESS", "SUCCESS_WITH_WARNING"]

    res_stats = client.get(f'/datasets/{dataset_id}/stats')
    assert res_stats.status_code == 200
    assert res_stats.get_json()["ready"] is True


def test_cmpdi_regression_in_batch(client, app, tmp_path):
    """
    Regression Test:
    Ensures CMPDI Completed R&D projects PDF is processed through the batch pipeline
    yielding 88 canonical records, non-empty Q&A pool, and valid leakage-safe train/val/test splits.
    """
    setup_auth_user(client)

    cmpdi_pdf = os.path.abspath(os.path.join(app.root_path, '..', 'uploads', 'CMPDI_Completed_RD_projects_as_on_01.08.2026.pdf'))
    if not os.path.exists(cmpdi_pdf):
        pytest.skip("CMPDI PDF not present in uploads folder.")

    with open(cmpdi_pdf, "rb") as f:
        res = client.post('/datasets/', data={
            'name': 'CMPDI Batch Regression',
            'files': [(io.BytesIO(f.read()), 'CMPDI_Completed_RD_projects_as_on_01.08.2026.pdf')],
            'auto_start': 'false'
        }, content_type='multipart/form-data', headers={'Accept': 'application/json'})

    dataset_id = res.get_json()["dataset_id"]

    artifacts_dir = os.path.join(tmp_path, "cmpdi_batch_artifacts")
    runner = BatchDatasetRunner(output_base_dir=artifacts_dir, max_workers=1)
    report = runner.run_batch(app, dataset_id)

    assert report["status"] in ["COMPLETED", "SUCCESS", "SUCCESS_WITH_WARNING"]
    assert report["completed_documents"] == 1
    assert report["failed_documents"] == 0
    assert report["total_canonical_records"] == 88, f"Expected 88 records, got {report['total_canonical_records']}"
    assert report["accepted_qa"] > 0
    assert report["train_examples"] > 0
    assert report["validation_examples"] > 0
    assert report["test_examples"] > 0

    # Ensure manifest and split report exist
    assert os.path.exists(os.path.join(artifacts_dir, dataset_id, "dataset_manifest.json"))
    assert os.path.exists(os.path.join(artifacts_dir, dataset_id, "split_report.json"))
    assert os.path.exists(os.path.join(artifacts_dir, dataset_id, "train.jsonl"))


def test_multi_pdf_real_documents_batch(client, app, tmp_path):
    """
    Test batch pipeline with multiple real mining PDFs (CMPDI Completed + CMPDI Ongoing).
    Verifies document isolation, master aggregation, and source contribution.
    """
    setup_auth_user(client)

    pdf1 = os.path.abspath(os.path.join(app.root_path, '..', 'uploads', 'CMPDI_Completed_RD_projects_as_on_01.08.2026.pdf'))
    pdf2 = os.path.abspath(os.path.join(app.root_path, '..', 'uploads', 'CMPDI_On-going__RD_Projects_.pdf'))

    if not (os.path.exists(pdf1) and os.path.exists(pdf2)):
        pytest.skip("Test PDFs not found in uploads folder.")

    with open(pdf1, "rb") as f1, open(pdf2, "rb") as f2:
        res = client.post('/datasets/', data={
            'name': 'Dual Mining Batch',
            'files': [
                (io.BytesIO(f1.read()), 'CMPDI_Completed_RD_projects_as_on_01.08.2026.pdf'),
                (io.BytesIO(f2.read()), 'CMPDI_On-going__RD_Projects_.pdf')
            ],
            'auto_start': 'false'
        }, content_type='multipart/form-data', headers={'Accept': 'application/json'})

    dataset_id = res.get_json()["dataset_id"]

    artifacts_dir = os.path.join(tmp_path, "dual_batch_artifacts")
    runner = BatchDatasetRunner(output_base_dir=artifacts_dir, max_workers=2)
    report = runner.run_batch(app, dataset_id)

    assert report["status"] in ["COMPLETED", "PARTIAL_SUCCESS"]
    assert report["completed_documents"] >= 1
    assert report["total_canonical_records"] >= 88
    assert report["train_examples"] > 0
    assert report["validation_examples"] > 0
    assert report["test_examples"] > 0

    # Verify source contribution
    source_manifest_file = os.path.join(artifacts_dir, dataset_id, "source_manifest.json")
    assert os.path.exists(source_manifest_file)
    with open(source_manifest_file, "r", encoding="utf-8") as f:
        s_data = json.load(f)
    assert len(s_data["sources"]) == 2


def test_three_level_deduplication_and_diverse_retention():
    """Verify that Level 1, Level 2, and Level 3 work accurately without destroying distinct records."""
    deduplicator = DatasetDeduplicator(max_variants_per_fact=2)

    # 1. Distinct records with same question template must NOT be removed
    ex_doc_a = TrainingExample(
        example_id="ex_a_1",
        category="field_extraction",
        messages=[
            ChatMessage(role="user", content="What was the approved outlay for project 1?"),
            ChatMessage(role="assistant", content="The approved outlay was ₹25.99 lakh.")
        ],
        provenance=Provenance(document_id="doc_a", source_filename="DocA.pdf", source_hash="h1", page_numbers=[1]),
        metadata={"record_id": "1", "document_id": "doc_a"}
    )
    ex_doc_b = TrainingExample(
        example_id="ex_b_1",
        category="field_extraction",
        messages=[
            ChatMessage(role="user", content="What was the approved outlay for project 1?"),
            ChatMessage(role="assistant", content="The approved outlay was ₹1410.40 lakh.")
        ],
        provenance=Provenance(document_id="doc_b", source_filename="DocB.pdf", source_hash="h2", page_numbers=[1]),
        metadata={"record_id": "1", "document_id": "doc_b"}
    )

    # 2. Level 1 Exact duplicate
    ex_a_exact = TrainingExample(
        example_id="ex_a_dup",
        category="field_extraction",
        messages=[
            ChatMessage(role="user", content="What was the approved outlay for project 1?"),
            ChatMessage(role="assistant", content="The approved outlay was ₹25.99 lakh.")
        ],
        provenance=Provenance(document_id="doc_a", source_filename="DocA.pdf", source_hash="h1", page_numbers=[1]),
        metadata={"record_id": "1", "document_id": "doc_a"}
    )

    # 3. Level 2 Near-Exact duplicate (minor formatting difference, same numbers & entity)
    ex_a_near = TrainingExample(
        example_id="ex_a_near",
        category="field_extraction",
        messages=[
            ChatMessage(role="user", content="What was the approved outlay for project 1?"),
            ChatMessage(role="assistant", content="The approved outlay was ₹25.99 lakh for project 1.")
        ],
        provenance=Provenance(document_id="doc_a", source_filename="DocA.pdf", source_hash="h1", page_numbers=[1]),
        metadata={"record_id": "1", "document_id": "doc_a"}
    )

    # 4. Level 3 Semantic diverse variants: up to 2 kept for same record fact
    ex_a_sem1 = TrainingExample(
        example_id="ex_a_sem1",
        category="multi_field",
        messages=[
            ChatMessage(role="user", content="Who implemented project 1 and what was its approved outlay?"),
            ChatMessage(role="assistant", content="Project 1 was implemented by IIT-ISM with an approved outlay of ₹25.99 lakh.")
        ],
        provenance=Provenance(document_id="doc_a", source_filename="DocA.pdf", source_hash="h1", page_numbers=[1]),
        metadata={"record_id": "1", "document_id": "doc_a"}
    )
    ex_a_sem2 = TrainingExample(
        example_id="ex_a_sem2",
        category="multi_field",
        messages=[
            ChatMessage(role="user", content="Which agency ran project 1 and how much funding was approved?"),
            ChatMessage(role="assistant", content="Project 1 was run by IIT-ISM with funding of ₹25.99 lakh.")
        ],
        provenance=Provenance(document_id="doc_a", source_filename="DocA.pdf", source_hash="h1", page_numbers=[1]),
        metadata={"record_id": "1", "document_id": "doc_a"}
    )
    ex_a_sem3 = TrainingExample(
        example_id="ex_a_sem3",
        category="multi_field",
        messages=[
            ChatMessage(role="user", content="Identify the implementing agency and approved cost for project 1."),
            ChatMessage(role="assistant", content="Implemented by IIT-ISM, cost ₹25.99 lakh.")
        ],
        provenance=Provenance(document_id="doc_a", source_filename="DocA.pdf", source_hash="h1", page_numbers=[1]),
        metadata={"record_id": "1", "document_id": "doc_a"}
    )

    unique, report = deduplicator.global_deduplicate([
        ex_doc_a, ex_doc_b, ex_a_exact, ex_a_near, ex_a_sem1, ex_a_sem2, ex_a_sem3
    ])

    # Both Doc A and Doc B must be kept (NOT collapsed like in old deduplicator!)
    kept_ids = {e.example_id for e in unique}
    assert "ex_a_1" in kept_ids
    assert "ex_b_1" in kept_ids

    # Exact duplicate must be removed
    assert "ex_a_dup" not in kept_ids
    assert report["exact_duplicates"] >= 1

    # Near-exact duplicate must be removed
    assert "ex_a_near" not in kept_ids
    assert report["near_duplicates"] >= 1

    # Semantic variant: 2 kept, 3rd removed
    assert "ex_a_sem1" in kept_ids
    assert "ex_a_sem2" in kept_ids
    assert "ex_a_sem3" not in kept_ids
    assert report["semantic_duplicates"] >= 1
    assert report["retained_diverse_variants"] >= 1


def test_multi_category_generator_coverage():
    """Verify that dataset generator creates rich, diverse categories from canonical records."""
    generator = DatasetGenerator()
    doc = CanonicalDocument(
        document_id="doc_test_mining",
        source_filename="Coal_RD_Report.pdf",
        source_hash="testhash123",
        total_pages=2,
        records=[
            CanonicalRecord(
                source_document_id="doc_test_mining",
                page_number=1,
                record_id="rec_01",
                serial_number=73,
                title="Development of Inversion Algorithm for Mine Fire Prediction",
                implementing_agency="IIT-ISM, Dhanbad",
                project_code="CIL/R&D/73",
                approved_outlay="25.99",
                month_start="Apr 2021",
                month_complete="Mar 2024",
                source_text="73 Development of Inversion Algorithm for Mine Fire Prediction IIT-ISM, Dhanbad CIL/R&D/73 25.99 Apr 2021 Mar 2024"
            ),
            CanonicalRecord(
                source_document_id="doc_test_mining",
                page_number=2,
                record_id="rec_02",
                serial_number=74,
                title="Ventilation Optimization and Methane Drainage in Deep Seams",
                implementing_agency="CMPDI",
                project_code="CIL/R&D/74",
                approved_outlay="84.50",
                month_start="Jul 2021",
                month_complete="Dec 2023",
                source_text="74 Ventilation Optimization and Methane Drainage in Deep Seams CMPDI CIL/R&D/74 84.50 Jul 2021 Dec 2023"
            )
        ]
    )

    examples = generator.generate_from_document(doc)
    categories = {ex.category for ex in examples}

    assert "field_extraction" in categories
    assert "entity" in categories
    assert "temporal" in categories
    assert "numerical" in categories
    assert "multi_field" in categories
    assert "multi_hop" in categories
    assert "semantic_domain" in categories
    assert "comparison" in categories

    # Verify that currency is formatted cleanly
    outlay_examples = [ex for ex in examples if ex.category == "numerical"]
    assert any("₹25.99 lakh" in next(m.content for m in ex.messages if m.role == "assistant") for ex in outlay_examples)


def test_quality_gates_engine_evaluation():
    """Verify that quality gates engine detects valid vs invalid dataset configurations."""
    engine = QualityGateEngine()

    ex_train = TrainingExample(
        example_id="ex_tr",
        category="field_extraction",
        messages=[
            ChatMessage(role="user", content="For project 73 ('Mine Fire Algorithm'), what was the approved outlay?"),
            ChatMessage(role="assistant", content="The approved outlay was ₹25.99 lakh.")
        ],
        provenance=Provenance(document_id="doc1", source_filename="Doc1.pdf", source_hash="h1", page_numbers=[1], element_ids=["el1"]),
        metadata={"record_id": "73", "document_id": "doc1"}
    )
    ex_val = TrainingExample(
        example_id="ex_va",
        category="field_extraction",
        messages=[
            ChatMessage(role="user", content="For project 74 ('Ventilation Optimization'), what was the approved outlay?"),
            ChatMessage(role="assistant", content="The approved outlay was ₹84.50 lakh.")
        ],
        provenance=Provenance(document_id="doc1", source_filename="Doc1.pdf", source_hash="h1", page_numbers=[2], element_ids=["el2"]),
        metadata={"record_id": "74", "document_id": "doc1"}
    )
    ex_test = TrainingExample(
        example_id="ex_te",
        category="field_extraction",
        messages=[
            ChatMessage(role="user", content="For project 75 ('CBM Exploration'), what was the approved outlay?"),
            ChatMessage(role="assistant", content="The approved outlay was ₹120.00 lakh.")
        ],
        provenance=Provenance(document_id="doc2", source_filename="Doc2.pdf", source_hash="h2", page_numbers=[1], element_ids=["el3"]),
        metadata={"record_id": "75", "document_id": "doc2"}
    )

    results = engine.evaluate_gates(
        train_examples=[ex_train],
        val_examples=[ex_val],
        test_examples=[ex_test],
        topic_counts={"Mine Fire": 1, "Ventilation": 1, "CBM": 1},
        doc_counts={"Doc1.pdf": 2, "Doc2.pdf": 1}
    )

    assert results["status"] == "READY FOR FINE-TUNING"
    assert results["gates"]["zero_train_test_overlap"]["passed"] is True
    assert results["gates"]["record_leakage_safety"]["passed"] is True
    assert results["gates"]["non_empty_splits"]["passed"] is True


def test_dataset_delete_realtime_endpoint(client, app):
    """Test POST /datasets/<dataset_id>/delete endpoint removes job, child documents, and disk folders."""
    setup_auth_user(client)

    job_id = "dataset_to_delete_test_99"
    art_dir = os.path.join(app.root_path, '..', 'artifacts', 'datasets', job_id)

    # 1. Create a dummy dataset job and document job in db
    with app.app_context():
        user = User.query.filter_by(username='batch_tester').first()
        job = DatasetJob(
            id=job_id,
            name="Job To Be Deleted",
            user_id=user.id,
            status="COMPLETED",
            total_documents=1,
            completed_documents=1
        )
        doc = DocumentJob(
            id="doc_child_to_delete_99",
            dataset_job_id=job_id,
            filename="test_doc.pdf",
            file_path="dummy.pdf"
        )
        db.session.add(job)
        db.session.add(doc)
        db.session.commit()

        # Create dummy artifact folder
        os.makedirs(art_dir, exist_ok=True)
        with open(os.path.join(art_dir, "train.jsonl"), "w") as f:
            f.write("{}\n")

    assert os.path.exists(art_dir)

    # 2. Call DELETE endpoint
    res = client.post(f'/datasets/{job_id}/delete', headers={'Accept': 'application/json'})
    assert res.status_code == 200
    data = res.get_json()
    assert data["ok"] is True
    assert data["dataset_id"] == job_id

    # 3. Verify DB deletion
    with app.app_context():
        assert DatasetJob.query.get(job_id) is None
        assert DocumentJob.query.get("doc_child_to_delete_99") is None

    # 4. Verify artifact directory deletion
    assert not os.path.exists(art_dir)

    # 5. Verify deleting again gives 404
    res2 = client.post(f'/datasets/{job_id}/delete', headers={'Accept': 'application/json'})
    assert res2.status_code == 404


