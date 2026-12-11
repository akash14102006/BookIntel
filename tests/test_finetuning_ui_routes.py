import os
import json
import pytest
from app.models import db, User, Book

def setup_user_and_book(client, app, tmp_path):
    # Register and login
    client.post('/auth/register', data={
        'username': 'ftuser',
        'email': 'ftuser@example.com',
        'password': 'password123',
        'confirm_password': 'password123'
    })
    client.post('/auth/login', data={
        'email': 'ftuser@example.com',
        'password': 'password123'
    })

    # Create dummy PDF file
    pdf_path = os.path.join(tmp_path, "sample_doc.pdf")
    with open(pdf_path, "wb") as f:
        f.write(b"%PDF-1.4 dummy content for tests")

    with app.app_context():
        user = User.query.filter_by(email='ftuser@example.com').first()
        book = Book(
            title="Fine-Tuning Sample Book",
            author="Test Author",
            file_path=pdf_path,
            user_id=user.id,
            processing_status='completed',
            processing_progress=100
        )
        db.session.add(book)
        db.session.commit()
        book_id = book.id

    return book_id, pdf_path


def test_view_book_contains_mode_switcher_and_finetuning_workspace(client, app, tmp_path):
    book_id, _ = setup_user_and_book(client, app, tmp_path)
    res = client.get(f'/books/{book_id}')
    assert res.status_code == 200
    html = res.get_data(as_text=True)

    # Check top-level mode navigation
    assert 'mode-navigation-bar' in html
    assert 'RAG / Study' in html
    assert 'Fine-Tuning' in html
    assert 'mode-panel-rag' in html
    assert 'mode-panel-finetuning' in html

    # Check Fine-Tuning workspace components
    assert 'ft-workspace' in html
    assert 'ft-stepper-box' in html
    assert 'ft-stats-section' in html
    assert 'ft-empty-state' in html
    assert 'ft-artifacts-section' in html
    assert 'train.jsonl' in html
    assert 'validation.jsonl' in html
    assert 'test.jsonl' in html
    assert 'rejected.jsonl' in html
    assert 'dataset_manifest.json' in html


def test_finetuning_status_endpoint_empty_and_ready(client, app, tmp_path):
    book_id, _ = setup_user_and_book(client, app, tmp_path)
    res = client.get(f'/books/{book_id}/finetuning/status')
    assert res.status_code == 200
    data = res.get_json()
    assert 'status' in data
    assert 'ready' in data
    assert 'file_hash' in data


def test_finetuning_artifacts_endpoints_with_mocked_artifacts(client, app, tmp_path):
    book_id, pdf_path = setup_user_and_book(client, app, tmp_path)

    # Compute doc_id matching books.py logic
    from app.services.dataset_pipeline.pipeline_runner import DatasetPipelineRunner
    file_hash = DatasetPipelineRunner.compute_sha256(pdf_path)
    doc_id = f"doc_{file_hash[:12]}"

    # Setup artifact folder structure
    doc_dir = os.path.join(app.root_path, '..', 'artifacts', 'documents', doc_id)
    dataset_dir = os.path.join(doc_dir, "dataset")
    review_dir = os.path.join(doc_dir, "review")
    tables_dir = os.path.join(doc_dir, "tables")
    os.makedirs(dataset_dir, exist_ok=True)
    os.makedirs(review_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    # 1. Canonical document files
    with open(os.path.join(doc_dir, "canonical_document.md"), "w", encoding="utf-8") as f:
        f.write("# Sample Document\n[PAGE 1]\nIntroduction text\n")
    with open(os.path.join(doc_dir, "canonical_document.json"), "w", encoding="utf-8") as f:
        json.dump({"document_id": doc_id, "total_pages": 1, "pages": []}, f)

    # 2. Manifest & Report
    with open(os.path.join(doc_dir, "dataset_manifest.json"), "w", encoding="utf-8") as f:
        json.dump({
            "total_examples": 10,
            "train_count": 8,
            "val_count": 1,
            "test_count": 1,
            "rejected_count": 2,
            "pages_covered": [1],
            "tables_covered": 1
        }, f)
    with open(os.path.join(doc_dir, "processing_report.json"), "w", encoding="utf-8") as f:
        json.dump({
            "pages_total": 1,
            "train_examples": 8,
            "val_examples": 1,
            "test_examples": 1,
            "rejected_examples": 2,
            "duplicates_removed": 0
        }, f)

    # 3. JSONL splits
    sample_ex = {
        "id": "ex_test_001",
        "category": "factual_extraction",
        "messages": [
            {"role": "user", "content": "What is the document about?"},
            {"role": "assistant", "content": "Introduction text."}
        ],
        "provenance": {"page_numbers": [1]},
        "validation_passed": True
    }
    with open(os.path.join(dataset_dir, "train.jsonl"), "w", encoding="utf-8") as f:
        f.write(json.dumps(sample_ex) + "\n")
    with open(os.path.join(dataset_dir, "validation.jsonl"), "w", encoding="utf-8") as f:
        f.write(json.dumps(sample_ex) + "\n")
    with open(os.path.join(dataset_dir, "test.jsonl"), "w", encoding="utf-8") as f:
        f.write(json.dumps(sample_ex) + "\n")

    # 4. Rejected JSONL
    rejected_record = {
        "question": "Invalid question?",
        "proposed_answer": "No source.",
        "page_number": 1,
        "rejection_reason": "numeric_mismatch"
    }
    with open(os.path.join(dataset_dir, "rejected.jsonl"), "w", encoding="utf-8") as f:
        f.write(json.dumps(rejected_record) + "\n")

    # 5. Tables
    with open(os.path.join(tables_dir, "table_p1_1.json"), "w", encoding="utf-8") as f:
        json.dump({
            "table_id": "tab_p1_1",
            "page_number": 1,
            "headers": ["Col A", "Col B"],
            "rows": [["1", "2"]],
            "markdown": "| Col A | Col B |\n| --- | --- |\n| 1 | 2 |"
        }, f)

    # 6. Review queue
    review_item = {
        "example_id": "rev_001",
        "question": "Review Question?",
        "answer": "Review Answer.",
        "page_number": 1,
        "category": "table_qa",
        "decision": "pending"
    }
    with open(os.path.join(review_dir, "review.jsonl"), "w", encoding="utf-8") as f:
        f.write(json.dumps(review_item) + "\n")
    with open(os.path.join(review_dir, "review.csv"), "w", encoding="utf-8") as f:
        f.write("example_id,question,answer,page_number,category,decision,notes\n")
        f.write("rev_001,Review Question?,Review Answer.,1,table_qa,pending,\n")

    # TEST /finetuning/status
    res = client.get(f'/books/{book_id}/finetuning/status')
    assert res.status_code == 200
    assert res.get_json()['ready'] is True

    # TEST /finetuning/stats
    res = client.get(f'/books/{book_id}/finetuning/stats')
    assert res.status_code == 200
    stats = res.get_json()
    assert stats['training_examples'] == 8
    assert stats['validation_examples'] == 1
    assert stats['test_examples'] == 1
    assert stats['rejected_examples'] == 2

    # TEST /finetuning/document
    res = client.get(f'/books/{book_id}/finetuning/document')
    assert res.status_code == 200
    assert "Introduction text" in res.get_json()['markdown']

    # TEST /finetuning/tables
    res = client.get(f'/books/{book_id}/finetuning/tables')
    assert res.status_code == 200
    tables = res.get_json()['tables']
    assert len(tables) >= 1
    assert tables[0]['headers'] == ["Col A", "Col B"]

    # TEST /finetuning/examples
    res = client.get(f'/books/{book_id}/finetuning/examples?split=train&page=1&page_size=10')
    assert res.status_code == 200
    ex_data = res.get_json()
    assert ex_data['total_count'] == 1
    assert ex_data['items'][0]['id'] == 'ex_test_001'

    # TEST /finetuning/rejected
    res = client.get(f'/books/{book_id}/finetuning/rejected?page=1&page_size=10')
    assert res.status_code == 200
    rej_data = res.get_json()
    assert rej_data['total_count'] == 1
    assert rej_data['items'][0]['rejection_reason'] == 'numeric_mismatch'

    # TEST /finetuning/review (GET)
    res = client.get(f'/books/{book_id}/finetuning/review')
    assert res.status_code == 200
    rev_data = res.get_json()
    assert len(rev_data['items']) == 1
    assert rev_data['items'][0]['example_id'] == 'rev_001'

    # TEST /finetuning/review/<example_id> (POST accept)
    res = client.post(f'/books/{book_id}/finetuning/review/rev_001', json={'action': 'accept'})
    assert res.status_code == 200
    assert res.get_json()['status'] == 'updated'

    # Verify decision persisted to review.jsonl
    with open(os.path.join(review_dir, "review.jsonl"), "r", encoding="utf-8") as f:
        updated = json.loads(f.readline())
        assert updated['decision'] == 'accepted'

    # TEST /finetuning/download/<artifact_name>
    res = client.get(f'/books/{book_id}/finetuning/download/train.jsonl')
    assert res.status_code == 200
    assert b"ex_test_001" in res.data

    res = client.get(f'/books/{book_id}/finetuning/download/dataset_manifest.json')
    assert res.status_code == 200
    assert b"total_examples" in res.data
