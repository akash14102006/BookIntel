import os
import io
import json
import pytest
from app.models import db, User, DatasetJob, DocumentJob

COAL_PDF_PATH = r"C:\Users\akash\Downloads\PS 2 Datasets\Coal Statistics\Pdf\coal_171023.pdf"

def setup_user(client):
    client.post('/auth/register', data={
        'username': 'upload_tester',
        'email': 'upload_test@example.com',
        'password': 'password123',
        'confirm_password': 'password123'
    })
    client.post('/auth/login', data={
        'email': 'upload_test@example.com',
        'password': 'password123'
    })

def test_small_pdf_upload_returns_immediate_json(client, app):
    setup_user(client)
    pdf_content = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\ntrailer\n<< /Root 1 0 R >>\n%%EOF"
    data = {
        'files': (io.BytesIO(pdf_content), 'test_small.pdf'),
        'name': 'Small PDF Unit Test',
        'auto_start': 'false'
    }
    response = client.post(
        '/datasets/',
        data=data,
        content_type='multipart/form-data',
        headers={'Accept': 'application/json'}
    )
    assert response.status_code == 201
    assert 'application/json' in response.content_type
    json_data = response.get_json()
    assert json_data['success'] is True
    assert json_data['ok'] is True
    assert json_data['status'] == 'QUEUED'
    assert json_data['total_documents'] == 1
    assert 'redirect_url' in json_data
    assert json_data['document_id'] is not None

    with app.app_context():
        doc = DocumentJob.query.filter_by(id=json_data['document_id']).first()
        assert doc is not None
        assert doc.status == 'QUEUED'
        assert doc.filename == 'test_small.pdf'

def test_malformed_pdf_marked_failed_in_batch(client, app):
    setup_user(client)
    fake_content = b"Not a valid PDF header content"
    data = {
        'files': (io.BytesIO(fake_content), 'bad_file.pdf'),
        'name': 'Malformed PDF Test',
        'auto_start': 'false'
    }
    response = client.post(
        '/datasets/',
        data=data,
        content_type='multipart/form-data',
        headers={'Accept': 'application/json'}
    )
    assert response.status_code == 201
    assert 'application/json' in response.content_type
    json_data = response.get_json()
    assert json_data['success'] is True
    doc_id = json_data['document_id']
    with app.app_context():
        doc = DocumentJob.query.filter_by(id=doc_id).first()
        assert doc is not None
        assert doc.status == 'FAILED'
        assert 'Malformed or corrupted PDF' in doc.error_message

def test_non_pdf_extension_rejected_as_clean_json(client, app):
    setup_user(client)
    data = {
        'files': (io.BytesIO(b"random content"), 'document.docx'),
        'name': 'Word Doc Test',
        'auto_start': 'false'
    }
    response = client.post(
        '/datasets/',
        data=data,
        content_type='multipart/form-data',
        headers={'Accept': 'application/json'}
    )
    assert response.status_code == 400
    assert 'application/json' in response.content_type
    json_data = response.get_json()
    assert json_data['success'] is False
    assert json_data['error']['code'] == 'INVALID_FILE_TYPE'

def test_large_coal_pdf_upload_immediate_queue(client, app):
    """Verifies that the ~57.64 MB PDF (coal_171023.pdf) uploads successfully without 413 error."""
    if not os.path.exists(COAL_PDF_PATH):
        pytest.skip(f"Coal PDF not found at {COAL_PDF_PATH}")

    setup_user(client)
    file_size_mb = round(os.path.getsize(COAL_PDF_PATH) / (1024 * 1024), 2)
    assert file_size_mb > 50.0  # Confirms it is the actual 57.64 MB file

    with open(COAL_PDF_PATH, 'rb') as f:
        data = {
            'files': (f, 'coal_171023.pdf'),
            'name': 'Coal 171023 Large PDF Test',
            'auto_start': 'false'  # immediate upload test
        }
        response = client.post(
            '/datasets/',
            data=data,
            content_type='multipart/form-data',
            headers={'Accept': 'application/json'}
        )

    assert response.status_code == 201, f"Got status {response.status_code}: {response.get_data(as_text=True)}"
    assert 'application/json' in response.content_type
    json_data = response.get_json()
    assert json_data['success'] is True
    assert json_data['status'] == 'QUEUED'
    assert json_data['total_documents'] == 1

    # Verify database state
    with app.app_context():
        doc = DocumentJob.query.filter_by(id=json_data['document_id']).first()
        assert doc is not None
        assert doc.status == 'QUEUED'
        assert doc.page_count == 174
        assert doc.file_size == os.path.getsize(COAL_PDF_PATH)

def test_document_retry_endpoint(client, app):
    setup_user(client)
    pdf_content = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\ntrailer\n<< /Root 1 0 R >>\n%%EOF"
    data = {
        'files': (io.BytesIO(pdf_content), 'test_retry.pdf'),
        'name': 'Retry Test Dataset',
        'auto_start': 'false'
    }
    create_resp = client.post(
        '/datasets/',
        data=data,
        content_type='multipart/form-data',
        headers={'Accept': 'application/json'}
    )
    dataset_id = create_resp.get_json()['dataset_id']
    doc_id = create_resp.get_json()['document_id']

    # Set document to FAILED in DB to simulate failure
    with app.app_context():
        doc = DocumentJob.query.filter_by(id=doc_id).first()
        doc.status = 'FAILED'
        doc.error_message = 'Simulated timeout during table parsing'
        db.session.commit()

    # Call retry
    retry_resp = client.post(f'/datasets/{dataset_id}/retry/{doc_id}', headers={'Accept': 'application/json'})
    assert retry_resp.status_code == 200
    assert retry_resp.get_json()['ok'] is True

    # Verify document reset to QUEUED
    with app.app_context():
        doc = DocumentJob.query.filter_by(id=doc_id).first()
        assert doc.status == 'QUEUED'
        assert doc.stage == 'Queued for retry'
        assert doc.error_message is None
