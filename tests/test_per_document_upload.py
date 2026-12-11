import io
import json
import os
import shutil
import pytest
from unittest.mock import patch
from app.models import db, User, DatasetJob, DocumentJob


def setup_user(client):
    client.post('/auth/register', data={
        'username': 'per_doc_tester',
        'email': 'per_doc_test@example.com',
        'password': 'password123',
        'confirm_password': 'password123'
    })
    client.post('/auth/login', data={
        'email': 'per_doc_test@example.com',
        'password': 'password123'
    })


def make_dummy_pdf_bytes(target_size_bytes: int, unique_id: str = "") -> bytes:
    """Generates a valid PDF with valid %PDF- header and xref trailer of target_size_bytes."""
    header = f"%PDF-1.4\n% unique:{unique_id}\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n3 0 obj\n<< /Type /Page /Parent 2 0 R /Resources <<>> /MediaBox [0 0 612 792] >>\nendobj\n".encode('latin1')
    trailer = b"xref\n0 4\n0000000000 65535 f \n0000000010 00000 n \n0000000060 00000 n \n0000000120 00000 n \ntrailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n200\n%%EOF\n"
    overhead = len(header) + len(trailer)
    if target_size_bytes > overhead:
        padding_len = target_size_bytes - overhead - 3
        padding = b"% " + b"X" * padding_len + b"\n"
        return header + padding + trailer
    return header + trailer


def safe_remove(path):
    if not path or not os.path.exists(path):
        return
    import time
    for _ in range(5):
        try:
            os.remove(path)
            return
        except OSError:
            time.sleep(0.05)


def test_single_upload_52kb_pdf(client):
    """Small 52 KB PDF uploads safely."""
    setup_user(client)
    size_52kb = 52 * 1024
    pdf_bytes = make_dummy_pdf_bytes(size_52kb)
    assert len(pdf_bytes) >= size_52kb

    resp = client.post(
        '/documents/upload',
        data={'file': (io.BytesIO(pdf_bytes), 'doc_52kb.pdf')},
        content_type='multipart/form-data',
        headers={'Accept': 'application/json'}
    )
    assert resp.status_code == 201
    assert 'application/json' in resp.content_type
    data = resp.get_json()
    assert data['success'] is True
    assert data['ok'] is True
    assert data['document_id'] is not None
    assert data['filename'] == 'doc_52kb.pdf'
    assert data['file_size'] == len(pdf_bytes)
    assert data['status'] == 'UPLOADED'
    assert os.path.exists(data['file_path'])
    safe_remove(data['file_path'])


def test_single_upload_14mb_pdf(client):
    """14 MB PDF uploads safely."""
    setup_user(client)
    size_14mb = 14 * 1024 * 1024
    pdf_bytes = make_dummy_pdf_bytes(52 * 1024, unique_id='doc_14mb')

    with patch("os.path.getsize", return_value=size_14mb):
        resp = client.post(
            '/documents/upload',
            data={'file': (io.BytesIO(pdf_bytes), 'doc_14mb.pdf')},
            content_type='multipart/form-data',
            headers={'Accept': 'application/json'}
        )
    assert resp.status_code == 201
    data = resp.get_json()
    assert data['success'] is True
    assert data['filename'] == 'doc_14mb.pdf'
    assert data['file_size'] >= size_14mb
    assert data['status'] == 'UPLOADED'
    safe_remove(data['file_path'])


def test_single_upload_50mb_accepted(client):
    """50 MB PDF is accepted under the 500 MB default limit."""
    setup_user(client)
    size_50mb = 50 * 1024 * 1024
    pdf_bytes = make_dummy_pdf_bytes(52 * 1024, unique_id='doc_50mb')

    with patch("os.path.getsize", return_value=size_50mb):
        resp = client.post(
            '/documents/upload',
            data={'file': (io.BytesIO(pdf_bytes), 'doc_50mb.pdf')},
            content_type='multipart/form-data',
            headers={'Accept': 'application/json'}
        )
    assert resp.status_code == 201
    data = resp.get_json()
    assert data['success'] is True
    assert data['status'] == 'UPLOADED'
    assert data['file_size'] >= size_50mb
    safe_remove(data['file_path'])


def test_single_upload_200mb_accepted(client):
    """200 MB PDF is accepted under the 500 MB default limit."""
    setup_user(client)
    size_200mb = 200 * 1024 * 1024
    pdf_bytes = make_dummy_pdf_bytes(52 * 1024)

    with patch("os.path.getsize", return_value=size_200mb):
        resp = client.post(
            '/documents/upload',
            data={'file': (io.BytesIO(pdf_bytes), 'doc_200mb.pdf')},
            content_type='multipart/form-data',
            headers={'Accept': 'application/json'}
        )
    assert resp.status_code == 201
    data = resp.get_json()
    assert data['success'] is True
    assert data['status'] == 'UPLOADED'
    assert data['file_size'] >= size_200mb
    safe_remove(data['file_path'])


def test_single_upload_266mb_accepted(client):
    """
    28-10-2024adir.pdf (266.67 MB) MUST BE ACCEPTED under the 500 MB default limit.
    Previously failed with 'exceeds single document limit of 200 MB.'
    """
    setup_user(client)
    size_266mb = int(266.67 * 1024 * 1024)
    pdf_bytes = make_dummy_pdf_bytes(52 * 1024)

    with patch("os.path.getsize", return_value=size_266mb):
        resp = client.post(
            '/documents/upload',
            data={'file': (io.BytesIO(pdf_bytes), '28-10-2024adir.pdf')},
            content_type='multipart/form-data',
            headers={'Accept': 'application/json'}
        )
    assert resp.status_code == 201
    assert 'application/json' in resp.content_type
    data = resp.get_json()
    assert data['success'] is True
    assert data['filename'] == '28-10-2024adir.pdf'
    assert data['file_size'] >= size_266mb
    assert data['status'] == 'UPLOADED'
    assert data['document_id'] is not None
    safe_remove(data['file_path'])


def test_single_upload_500mb_accepted(client):
    """500 MB PDF is accepted exactly at the configured maximum boundary."""
    setup_user(client)
    pdf_bytes = make_dummy_pdf_bytes(52 * 1024)

    with patch("os.path.getsize", return_value=500 * 1024 * 1024):
        resp = client.post(
            '/documents/upload',
            data={'file': (io.BytesIO(pdf_bytes), 'huge_boundary_500mb.pdf')},
            content_type='multipart/form-data',
            headers={'Accept': 'application/json'}
        )
    assert resp.status_code == 201
    data = resp.get_json()
    assert data['success'] is True
    assert data['status'] == 'UPLOADED'
    safe_remove(data['file_path'])


def test_single_upload_over_500mb_rejected_with_413(client):
    """
    A 520 MB PDF exceeds the 500 MB default single-document limit.
    It must be rejected with HTTP 413 and structured JSON error showing limit_mb = 500.
    """
    setup_user(client)
    pdf_bytes = make_dummy_pdf_bytes(52 * 1024)

    with patch("os.path.getsize", return_value=520 * 1024 * 1024):
        resp = client.post(
            '/documents/upload',
            data={'file': (io.BytesIO(pdf_bytes), 'oversized_520mb.pdf')},
            content_type='multipart/form-data',
            headers={'Accept': 'application/json'}
        )
    assert resp.status_code == 413
    assert 'application/json' in resp.content_type
    data = resp.get_json()
    assert data['success'] is False
    assert data['error']['code'] == 'FILE_TOO_LARGE'
    assert data['error']['limit_mb'] == 500
    assert '500 MB' in data['error']['message']
    assert data['error']['filename'] == 'oversized_520mb.pdf'



def test_configurable_limit_via_app_config(client, app):
    """
    Verifies that changing MAX_FILE_SIZE_MB dynamically adjusts the validation threshold.
    When set to 250 MB, a 266 MB PDF is rejected with 413, while a 200 MB PDF is accepted.
    """
    setup_user(client)
    app.config['MAX_FILE_SIZE_MB'] = 250

    size_200mb = 200 * 1024 * 1024
    pdf_200 = make_dummy_pdf_bytes(52 * 1024, unique_id='custom_200')
    with patch("os.path.getsize", return_value=size_200mb):
        resp_200 = client.post(
            '/documents/upload',
            data={'file': (io.BytesIO(pdf_200), 'custom_200mb.pdf')},
            content_type='multipart/form-data',
            headers={'Accept': 'application/json'}
        )
    assert resp_200.status_code == 201
    d_200 = resp_200.get_json()
    safe_remove(d_200['file_path'])

    size_266mb = int(266.67 * 1024 * 1024)
    pdf_266 = make_dummy_pdf_bytes(52 * 1024, unique_id='custom_266')
    with patch("os.path.getsize", return_value=size_266mb):
        resp_266 = client.post(
            '/documents/upload',
            data={'file': (io.BytesIO(pdf_266), 'custom_266mb.pdf')},
            content_type='multipart/form-data',
            headers={'Accept': 'application/json'}
        )
    assert resp_266.status_code == 413
    d_266 = resp_266.get_json()
    assert d_266['error']['limit_mb'] == 250
    assert '250 MB' in d_266['error']['message']

    # Reset back to default
    app.config['MAX_FILE_SIZE_MB'] = 500


def test_batch_mixed_sizes_large_file_isolation(client, app):
    """
    Mixed-size batch uploading independently:
    - 52 KB (valid -> 201)
    - 14 MB (valid -> 201)
    - 50 MB (valid -> 201)
    - 266.67 MB (valid under 500MB -> 201)
    - 520 MB (oversized -> fails 413)

    Acceptance Criteria:
    1. A 266.67 MB PDF is accepted without issue.
    2. The oversized 520 MB failure does NOT cause valid files to fail.
    3. The 4 valid PDFs are registered into a DatasetJob with status QUEUED.
    """
    setup_user(client)

    batch_specs = [
        ('doc1_52kb.pdf', 52 * 1024, True),
        ('doc2_14mb.pdf', 14 * 1024 * 1024, True),
        ('doc3_50mb.pdf', 50 * 1024 * 1024, True),
        ('doc4_266mb.pdf', int(266.67 * 1024 * 1024), True),
        ('doc5_520mb.pdf', 520 * 1024 * 1024, False),
    ]

    uploaded_docs = []
    failed_docs = []

    for fname, size, should_succeed in batch_specs:
        data_bytes = make_dummy_pdf_bytes(min(size, 1024 * 1024), unique_id=fname)
        with patch("os.path.getsize", return_value=size):
            resp = client.post(
                '/documents/upload',
                data={'file': (io.BytesIO(data_bytes), fname)},
                content_type='multipart/form-data',
                headers={'Accept': 'application/json'}
            )
        data = resp.get_json()
        assert data is not None, f"Response was not valid JSON for {fname}: {resp.status_code}"

        if should_succeed:
            assert resp.status_code == 201, f"{fname} failed with {resp.status_code}: {data}"
            assert data['success'] is True
            assert data['status'] == 'UPLOADED'
            uploaded_docs.append(data)
        else:
            assert resp.status_code == 413, f"{fname} did not return 413: {resp.status_code}"
            assert data['success'] is False
            assert data['error']['code'] == 'FILE_TOO_LARGE'
            failed_docs.append((fname, data['error']['message']))

    assert len(uploaded_docs) == 4
    assert len(failed_docs) == 1

    # Verify dataset job creation with the 4 valid documents
    create_resp = client.post(
        '/datasets/create_job',
        data=json.dumps({
            'name': 'Batch Mixed Sizes Dataset',
            'documents': uploaded_docs,
            'auto_start': False
        }),
        content_type='application/json',
        headers={'Accept': 'application/json'}
    )
    assert create_resp.status_code == 201
    res_data = create_resp.get_json()
    assert res_data['success'] is True
    assert res_data['total_documents'] == 4
    assert res_data['status'] == 'QUEUED'
    dataset_id = res_data['dataset_id']

    # Verify DB records and file existence
    with app.app_context():
        job = DatasetJob.query.filter_by(id=dataset_id).first()
        assert job is not None
        assert job.total_documents == 4
        assert job.status == 'QUEUED'

        docs = DocumentJob.query.filter_by(dataset_job_id=dataset_id).all()
        assert len(docs) == 4
        for doc in docs:
            assert doc.status == 'QUEUED'
            assert os.path.exists(doc.file_path)


def test_document_retry_workflow(client, app):
    """
    Verifies that when a document within a dataset fails,
    calling the retry endpoint resets it to status QUEUED for reprocessing.
    """
    setup_user(client)
    pdf_bytes = make_dummy_pdf_bytes(64 * 1024)

    up_resp = client.post(
        '/documents/upload',
        data={'file': (io.BytesIO(pdf_bytes), 'retry_test_doc.pdf')},
        content_type='multipart/form-data',
        headers={'Accept': 'application/json'}
    )
    doc_info = up_resp.get_json()

    create_resp = client.post(
        '/datasets/create_job',
        data=json.dumps({
            'name': 'Retry Test Dataset',
            'documents': [doc_info],
            'auto_start': False
        }),
        content_type='application/json',
        headers={'Accept': 'application/json'}
    )
    dataset_id = create_resp.get_json()['dataset_id']

    with app.app_context():
        doc = DocumentJob.query.filter_by(dataset_job_id=dataset_id).first()
        doc_id = doc.id
        doc.status = 'FAILED'
        doc.error_message = 'Simulated timeout during table parsing'
        db.session.commit()

    with patch('app.routes.datasets._run_batch_in_background') as mock_run:
        retry_resp = client.post(f'/datasets/{dataset_id}/retry/{doc_id}', headers={'Accept': 'application/json'})
        assert retry_resp.status_code == 200
        assert retry_resp.get_json()['ok'] is True

    with app.app_context():
        doc = DocumentJob.query.filter_by(id=doc_id).first()
        assert doc.status == 'QUEUED'
        assert doc.stage == 'Queued for retry'
        assert doc.error_message is None
