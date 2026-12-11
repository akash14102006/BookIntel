import os
import re
import json
import uuid
import shutil
import threading
from datetime import datetime, timezone
from flask import Blueprint, render_template, request, redirect, url_for, flash, current_app, jsonify, send_file
from flask_login import login_required, current_user
from werkzeug.utils import secure_filename

from app.models import db, DatasetJob, DocumentJob
from app.services.dataset_pipeline.batch_runner import BatchDatasetRunner
from app.services.dataset_pipeline.pipeline_runner import DatasetPipelineRunner
from app.services.dataset_pipeline.spreadsheet_processor import detect_file_type

bp = Blueprint('datasets', __name__)

BATCH_JOBS_LOCK = threading.Lock()
BATCH_LIVE_STATUS: dict = {}


def _run_batch_in_background(app, dataset_id: str, config: dict):
    """Background worker for batch dataset processing."""
    with app.app_context():
        try:
            with BATCH_JOBS_LOCK:
                BATCH_LIVE_STATUS[dataset_id] = {
                    'status': 'PROCESSING',
                    'stage': 'Starting batch',
                    'progress': 5
                }

            def on_progress(stage: str, pct: int):
                with BATCH_JOBS_LOCK:
                    if dataset_id in BATCH_LIVE_STATUS:
                        BATCH_LIVE_STATUS[dataset_id]['stage'] = stage
                        BATCH_LIVE_STATUS[dataset_id]['progress'] = pct

            runner = BatchDatasetRunner(
                output_base_dir=os.path.join(app.root_path, '..', 'artifacts', 'datasets')
            )
            runner.run_batch(app, dataset_id, config=config, progress_callback=on_progress)

            with BATCH_JOBS_LOCK:
                BATCH_LIVE_STATUS[dataset_id] = {
                    'status': 'COMPLETED',
                    'stage': 'Completed',
                    'progress': 100
                }
        except Exception as e:
            with BATCH_JOBS_LOCK:
                BATCH_LIVE_STATUS[dataset_id] = {
                    'status': 'FAILED',
                    'stage': 'Failed',
                    'progress': 100,
                    'error': str(e)
                }
            job = DatasetJob.query.get(dataset_id)
            if job:
                job.status = 'FAILED'
                job.status_reason = f"Batch failed with error: {e}"
                db.session.commit()


@bp.route('/', methods=['GET'])
@login_required
def index():
    """List historical dataset generation runs."""
    jobs = DatasetJob.query.filter_by(user_id=current_user.id).order_by(DatasetJob.created_at.desc()).all()
    return render_template('datasets/index.html', jobs=jobs)


@bp.route('/create', methods=['GET'])
@login_required
def create():
    """Render multi-document upload and batch dataset configuration UI."""
    max_file_mb = current_app.config.get('MAX_FILE_SIZE_MB', 500)
    return render_template('datasets/create.html', max_file_mb=max_file_mb)


def _handle_single_file_upload():
    """
    Accepts ONE file per HTTP request, validates it safely, stores it in a staging directory,
    and returns its document metadata and status='UPLOADED' immediately.
    """
    is_api_request = (
        request.is_json
        or request.headers.get('Accept') == 'application/json'
        or request.headers.get('X-Requested-With') == 'XMLHttpRequest'
    )

    try:
        uploaded_files = (
            request.files.getlist('file')
            or request.files.getlist('files')
            or request.files.getlist('files[]')
        )
        if not uploaded_files or not uploaded_files[0].filename or not uploaded_files[0].filename.strip():
            return jsonify({
                'success': False,
                'ok': False,
                'error': {
                    'code': 'NO_FILE_PROVIDED',
                    'message': 'No file was provided in the upload request.'
                }
            }), 400

        file_obj = uploaded_files[0]
        filename = file_obj.filename

        # Verify extension
        ALLOWED_EXTENSIONS = {'.pdf', '.xlsx', '.xls', '.csv'}
        ext = os.path.splitext(filename.lower())[1]
        if ext not in ALLOWED_EXTENSIONS:
            return jsonify({
                'success': False,
                'ok': False,
                'error': {
                    'code': 'INVALID_FILE_TYPE',
                    'message': f"File '{filename}' has an unsupported extension. Supported formats: PDF, XLSX, XLS, and CSV.",
                    'filename': filename
                }
            }), 400

        max_file_mb = current_app.config.get('MAX_FILE_SIZE_MB', 500)
        max_file_bytes = max_file_mb * 1024 * 1024

        # Verify host storage availability before writing large payloads
        upload_base = current_app.config['UPLOAD_FOLDER']
        try:
            total_disk, used_disk, free_disk = shutil.disk_usage(upload_base)
            if free_disk < (50 * 1024 * 1024):  # less than 50 MB free
                return jsonify({
                    'success': False,
                    'ok': False,
                    'error': {
                        'code': 'INSUFFICIENT_STORAGE',
                        'message': f"Server storage is nearly full ({round(free_disk / (1024 * 1024), 1)} MB free). Cannot safely accept '{filename}'.",
                        'filename': filename
                    }
                }), 507
        except Exception:
            pass

        # Staging path
        staging_token = uuid.uuid4().hex[:12]
        staging_dir = os.path.join(upload_base, 'staged_documents', staging_token)
        os.makedirs(staging_dir, exist_ok=True)
        safe_fname = secure_filename(filename) or f"doc_{uuid.uuid4().hex[:8]}{ext}"
        saved_path = os.path.join(staging_dir, safe_fname)
        file_obj.save(saved_path)

        file_size = os.path.getsize(saved_path)
        if file_size > max_file_bytes:
            try:
                os.remove(saved_path)
                os.rmdir(staging_dir)
            except OSError:
                pass
            return jsonify({
                'success': False,
                'ok': False,
                'error': {
                    'code': 'FILE_TOO_LARGE',
                    'message': f"File '{filename}' ({round(file_size/(1024*1024), 2)} MB) exceeds single document limit of {max_file_mb} MB.",
                    'filename': filename,
                    'file_size': file_size,
                    'limit_mb': max_file_mb,
                    'max_allowed_bytes': max_file_bytes
                }
            }), 413

        # Detect file type and validate headers
        f_type = detect_file_type(saved_path)
        page_cnt = 0

        if f_type == "pdf":
            # Magic bytes check
            with open(saved_path, 'rb') as f_check:
                header = f_check.read(5)
                if header != b'%PDF-':
                    try:
                        os.remove(saved_path)
                        os.rmdir(staging_dir)
                    except OSError:
                        pass
                    return jsonify({
                        'success': False,
                        'ok': False,
                        'error': {
                            'code': 'MALFORMED_PDF',
                            'message': f"File '{filename}' is malformed or corrupted (missing %PDF- header).",
                            'filename': filename
                        }
                    }), 400

            try:
                import pymupdf
                pdf = pymupdf.open(saved_path)
                page_cnt = len(pdf)
                pdf.close()
                del pdf
            except Exception:
                try:
                    import PyPDF2
                    with open(saved_path, 'rb') as f_pdf:
                        rdr = PyPDF2.PdfReader(f_pdf)
                        page_cnt = len(rdr.pages)
                except Exception:
                    page_cnt = 0
        elif f_type == "xlsx":
            try:
                import openpyxl
                wb = openpyxl.load_workbook(saved_path, read_only=True, data_only=True)
                page_cnt = len(wb.sheetnames)
                wb.close()
            except Exception:
                page_cnt = 1
        elif f_type == "xls":
            try:
                import xlrd
                wb = xlrd.open_workbook(saved_path, on_demand=True)
                page_cnt = len(wb.sheet_names())
            except Exception:
                page_cnt = 1
        elif f_type == "csv":
            page_cnt = 1

        file_hash = DatasetPipelineRunner.compute_sha256(saved_path)
        doc_id = f"doc_{file_hash[:12]}"

        return jsonify({
            'success': True,
            'ok': True,
            'document_id': doc_id,
            'filename': filename,
            'file_size': file_size,
            'file_path': saved_path,
            'file_hash': file_hash,
            'page_count': page_cnt,
            'file_type': f_type,
            'status': 'UPLOADED',
            'message': f"Document '{filename}' uploaded safely."
        }), 201

    except Exception as e:
        return jsonify({
            'success': False,
            'ok': False,
            'error': {
                'code': 'UPLOAD_ERROR',
                'message': f"Server error while storing document: {str(e)}"
            }
        }), 500


@bp.route('/documents/upload', methods=['POST'])
@bp.route('/upload_document', methods=['POST'])
@login_required
def upload_single_document():
    """Endpoint for uploading a single document independently."""
    return _handle_single_file_upload()


@bp.route('/process', methods=['POST'])
@bp.route('/create_job', methods=['POST'])
@login_required
def create_dataset_job_from_documents():
    """
    Creates a DatasetJob from a list of previously uploaded document records
    and queues background processing.
    """
    data = request.get_json(silent=True) or request.form.to_dict()
    if not data:
        return jsonify({
            'success': False,
            'ok': False,
            'error': {
                'code': 'MISSING_DATA',
                'message': 'No JSON payload provided for dataset creation.'
            }
        }), 400

    documents_info = data.get('documents') or []
    if not documents_info:
        return jsonify({
            'success': False,
            'ok': False,
            'error': {
                'code': 'NO_DOCUMENTS',
                'message': 'At least one successfully uploaded document is required.'
            }
        }), 400

    dataset_name = (data.get('name') or '').strip()
    if not dataset_name:
        first_clean = os.path.splitext(documents_info[0].get('filename', 'dataset'))[0].replace('_', ' ')
        dataset_name = f"{first_clean} Dataset" if len(documents_info) == 1 else f"Batch Dataset ({len(documents_info)} documents)"

    train_ratio = float(data.get('train_ratio', 0.80))
    val_ratio = float(data.get('val_ratio', 0.10))
    test_ratio = float(data.get('test_ratio', 0.10))
    seed = int(data.get('seed', 42))
    max_examples = data.get('max_examples_per_document')
    max_examples_int = int(max_examples) if max_examples and str(max_examples).isdigit() else None
    ocr_policy = str(data.get('ocr_policy', 'AUTO')).upper()
    auto_start = str(data.get('auto_start', 'true')).lower() in ['true', '1', 'yes']

    config_data = {
        'train_ratio': train_ratio,
        'val_ratio': val_ratio,
        'test_ratio': test_ratio,
        'seed': seed,
        'max_examples_per_document': max_examples_int,
        'ocr_policy': ocr_policy,
        'ocr_device': 'cpu'
    }

    dataset_id = f"dataset_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    upload_base = current_app.config['UPLOAD_FOLDER']
    batch_upload_dir = os.path.join(upload_base, 'datasets', dataset_id)
    os.makedirs(batch_upload_dir, exist_ok=True)

    dataset_job = DatasetJob(
        id=dataset_id,
        name=dataset_name,
        user_id=current_user.id,
        status='QUEUED',
        status_reason=f'Batch dataset created with {len(documents_info)} documents and queued for background processing.',
        total_documents=len(documents_info),
        completed_documents=0,
        failed_documents=0,
        config_json=json.dumps(config_data)
    )
    db.session.add(dataset_job)

    doc_jobs = []
    for d_info in documents_info:
        raw_path = d_info.get('file_path')
        filename = d_info.get('filename')
        safe_fname = secure_filename(filename) or f"doc_{uuid.uuid4().hex[:8]}.pdf"
        dest_path = os.path.join(batch_upload_dir, safe_fname)

        if raw_path and os.path.exists(raw_path):
            if os.path.abspath(raw_path) != os.path.abspath(dest_path):
                try:
                    shutil.move(raw_path, dest_path)
                except Exception:
                    shutil.copy2(raw_path, dest_path)
            file_path_for_job = dest_path
        else:
            file_path_for_job = dest_path

        doc_id = d_info.get('document_id') or f"doc_{uuid.uuid4().hex[:12]}"
        file_size = d_info.get('file_size') or (os.path.getsize(file_path_for_job) if os.path.exists(file_path_for_job) else 0)
        file_hash = d_info.get('file_hash') or (DatasetPipelineRunner.compute_sha256(file_path_for_job) if os.path.exists(file_path_for_job) else "")
        page_cnt = d_info.get('page_count', 0)

        doc_job = DocumentJob(
            id=doc_id,
            dataset_job_id=dataset_id,
            filename=filename,
            file_path=file_path_for_job,
            file_size=file_size,
            file_hash=file_hash,
            page_count=page_cnt,
            status='QUEUED',
            stage='Queued',
            progress=0
        )
        db.session.add(doc_job)
        doc_jobs.append(doc_job)

    db.session.commit()

    if auto_start:
        app_obj = current_app._get_current_object()
        thread = threading.Thread(
            target=_run_batch_in_background,
            args=(app_obj, dataset_id, config_data),
            daemon=True
        )
        thread.start()

    return jsonify({
        'success': True,
        'ok': True,
        'dataset_id': dataset_id,
        'document_id': doc_jobs[0].id if doc_jobs else None,
        'document_ids': [d.id for d in doc_jobs],
        'total_documents': len(doc_jobs),
        'status': 'QUEUED',
        'message': f'Dataset created with {len(doc_jobs)} documents and queued for background processing.',
        'redirect_url': url_for('datasets.view_dataset', dataset_id=dataset_id)
    }), 201


@bp.route('/<dataset_id>/process', methods=['POST'])
@login_required
def process_existing_dataset(dataset_id):
    """Triggers background processing for an existing dataset."""
    job = DatasetJob.query.get_or_404(dataset_id)
    if job.user_id and job.user_id != current_user.id:
        return jsonify({'error': 'Forbidden'}), 403

    config_data = {}
    if job.config_json:
        try:
            config_data = json.loads(job.config_json)
        except Exception:
            pass

    app_obj = current_app._get_current_object()
    thread = threading.Thread(
        target=_run_batch_in_background,
        args=(app_obj, dataset_id, config_data),
        daemon=True
    )
    thread.start()

    return jsonify({
        'success': True,
        'ok': True,
        'dataset_id': dataset_id,
        'status': 'QUEUED',
        'message': 'Dataset processing initiated in background.'
    }), 200


@bp.route('/', methods=['POST'])
@login_required
def upload_batch():
    """
    Accepts multiple PDF files, validates them safely, creates DatasetJob and DocumentJobs,
    and returns immediate JSON response while delegating heavy extraction to background processing.
    """
    is_api_request = (
        request.is_json
        or request.headers.get('Accept') == 'application/json'
        or request.headers.get('X-Requested-With') == 'XMLHttpRequest'
    )

    try:
        uploaded_files = request.files.getlist('files') or request.files.getlist('files[]')
        if not uploaded_files or len(uploaded_files) == 0 or (len(uploaded_files) == 1 and uploaded_files[0].filename == ''):
            if is_api_request:
                return jsonify({
                    'success': False,
                    'ok': False,
                    'error': {
                        'code': 'NO_FILES_PROVIDED',
                        'message': 'No files provided. Please select at least one PDF document.'
                    }
                }), 400
            flash('Please select at least one PDF document.', 'warning')
            return redirect(url_for('datasets.create'))

        # Filter out empty filenames
        valid_files = [f for f in uploaded_files if f.filename and f.filename.strip()]
        if not valid_files:
            if is_api_request:
                return jsonify({
                    'success': False,
                    'ok': False,
                    'error': {
                        'code': 'NO_VALID_FILES',
                        'message': 'No valid files selected.'
                    }
                }), 400
            flash('No valid files selected.', 'warning')
            return redirect(url_for('datasets.create'))

        # Verify extensions (PDF, XLSX, XLS, CSV)
        ALLOWED_EXTENSIONS = {'.pdf', '.xlsx', '.xls', '.csv'}
        for f in valid_files:
            ext = os.path.splitext(f.filename.lower())[1]
            if ext not in ALLOWED_EXTENSIONS:
                if is_api_request:
                    return jsonify({
                        'success': False,
                        'ok': False,
                        'error': {
                            'code': 'INVALID_FILE_TYPE',
                            'message': f"File '{f.filename}' has an unsupported extension. Supported formats: PDF, XLSX, XLS, and CSV.",
                            'filename': f.filename
                        }
                    }), 400
                flash(f"File '{f.filename}' is not supported. Please upload PDF, XLSX, XLS, or CSV files.", 'warning')
                return redirect(url_for('datasets.create'))

        # Config options
        dataset_name = (request.form.get('name') or '').strip()
        if not dataset_name:
            first_clean = os.path.splitext(valid_files[0].filename)[0].replace('_', ' ')
            dataset_name = f"{first_clean} Dataset" if len(valid_files) == 1 else f"Batch Dataset ({len(valid_files)} documents)"

        train_ratio = float(request.form.get('train_ratio', 0.80))
        val_ratio = float(request.form.get('val_ratio', 0.10))
        test_ratio = float(request.form.get('test_ratio', 0.10))
        seed = int(request.form.get('seed', 42))
        max_examples = request.form.get('max_examples_per_document')
        max_examples_int = int(max_examples) if max_examples and max_examples.isdigit() else None
        ocr_policy = request.form.get('ocr_policy', 'AUTO').upper()
        auto_start = request.form.get('auto_start', 'true').lower() in ['true', '1', 'yes']

        config_data = {
            'train_ratio': train_ratio,
            'val_ratio': val_ratio,
            'test_ratio': test_ratio,
            'seed': seed,
            'max_examples_per_document': max_examples_int,
            'ocr_policy': ocr_policy,
            'ocr_device': 'cpu'
        }

        dataset_id = f"dataset_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        upload_base = current_app.config['UPLOAD_FOLDER']
        batch_upload_dir = os.path.join(upload_base, 'datasets', dataset_id)
        os.makedirs(batch_upload_dir, exist_ok=True)

        dataset_job = DatasetJob(
            id=dataset_id,
            name=dataset_name,
            user_id=current_user.id,
            status='QUEUED',
            status_reason='Batch dataset created and queued for processing.',
            total_documents=len(valid_files),
            completed_documents=0,
            failed_documents=0,
            config_json=json.dumps(config_data)
        )
        db.session.add(dataset_job)

        max_file_mb = current_app.config.get('MAX_FILE_SIZE_MB', 500)
        max_file_bytes = max_file_mb * 1024 * 1024
        doc_jobs = []

        for file_obj in valid_files:
            safe_fname = secure_filename(file_obj.filename) or f"doc_{uuid.uuid4().hex[:8]}.pdf"
            saved_path = os.path.join(batch_upload_dir, safe_fname)
            file_obj.save(saved_path)

            file_size = os.path.getsize(saved_path)
            file_hash = DatasetPipelineRunner.compute_sha256(saved_path)
            doc_id = f"doc_{file_hash[:12]}"

            if file_size > max_file_bytes:
                doc_job = DocumentJob(
                    id=doc_id,
                    dataset_job_id=dataset_id,
                    filename=file_obj.filename,
                    file_path=saved_path,
                    file_size=file_size,
                    file_hash=file_hash,
                    page_count=0,
                    status='FAILED',
                    stage='Failed',
                    progress=100,
                    error_message=f"File exceeds single document size limit of {max_file_mb} MB.",
                    status_reason=f"File exceeds single document size limit of {max_file_mb} MB."
                )
                db.session.add(doc_job)
                doc_jobs.append(doc_job)
                continue

            f_type = detect_file_type(saved_path)
            page_cnt = 0

            if f_type == "pdf":
                # Check magic bytes: must begin with %PDF-
                is_valid_header = True
                with open(saved_path, 'rb') as f_check:
                    header = f_check.read(5)
                    if header != b'%PDF-':
                        is_valid_header = False

                if not is_valid_header:
                    doc_job = DocumentJob(
                        id=doc_id,
                        dataset_job_id=dataset_id,
                        filename=file_obj.filename,
                        file_path=saved_path,
                        file_size=file_size,
                        file_hash=file_hash,
                        page_count=0,
                        status='FAILED',
                        stage='Failed',
                        progress=100,
                        error_message="Malformed or corrupted PDF (missing %PDF- header).",
                        status_reason="Malformed or corrupted PDF (missing %PDF- header)."
                    )
                    db.session.add(doc_job)
                    doc_jobs.append(doc_job)
                    continue

                # Quick page count with PyMuPDF
                try:
                    import pymupdf
                    with pymupdf.open(saved_path) as pdf:
                        page_cnt = len(pdf)
                except Exception:
                    try:
                        import PyPDF2
                        with open(saved_path, 'rb') as f_pdf:
                            rdr = PyPDF2.PdfReader(f_pdf)
                            page_cnt = len(rdr.pages)
                    except Exception:
                        page_cnt = 0
            elif f_type == "xlsx":
                try:
                    import openpyxl
                    wb = openpyxl.load_workbook(saved_path, read_only=True, data_only=True)
                    page_cnt = len(wb.sheetnames)
                    wb.close()
                except Exception:
                    page_cnt = 1
            elif f_type == "xls":
                try:
                    import xlrd
                    wb = xlrd.open_workbook(saved_path)
                    page_cnt = wb.nsheets
                except Exception:
                    page_cnt = 1
            else:  # csv
                page_cnt = 1

            doc_job = DocumentJob(
                id=doc_id,
                dataset_job_id=dataset_id,
                filename=file_obj.filename,
                file_path=saved_path,
                file_size=file_size,
                file_hash=file_hash,
                page_count=page_cnt,
                status='QUEUED',
                stage='Queued',
                progress=0
            )
            db.session.add(doc_job)
            doc_jobs.append(doc_job)

        db.session.commit()

        if auto_start:
            app_obj = current_app._get_current_object()
            thread = threading.Thread(
                target=_run_batch_in_background,
                args=(app_obj, dataset_id, config_data),
                daemon=True
            )
            thread.start()

        if is_api_request:
            return jsonify({
                'success': True,
                'ok': True,
                'dataset_id': dataset_id,
                'document_id': doc_jobs[0].id if doc_jobs else None,
                'document_ids': [d.id for d in doc_jobs],
                'total_documents': len(valid_files),
                'status': 'QUEUED',
                'message': 'Files uploaded successfully. Dataset processing has been queued in the background.',
                'redirect_url': url_for('datasets.view_dataset', dataset_id=dataset_id)
            }), 201

        flash(f"Dataset '{dataset_name}' created with {len(valid_files)} documents.", "success")
        return redirect(url_for('datasets.view_dataset', dataset_id=dataset_id))

    except Exception as e:
        db.session.rollback()
        if is_api_request:
            return jsonify({
                'success': False,
                'ok': False,
                'error': {
                    'code': 'PROCESSING_ERROR',
                    'message': f"Unexpected server error during upload: {str(e)}"
                }
            }), 500
        flash(f"Upload failed: {str(e)}", "danger")
        return redirect(url_for('datasets.create'))


@bp.route('/<dataset_id>', methods=['GET'])
@login_required
def view_dataset(dataset_id):
    """Render batch dataset progress and master dataset dashboard."""
    job = DatasetJob.query.get_or_404(dataset_id)
    if job.user_id and job.user_id != current_user.id:
        flash("You do not have access to this dataset.", "danger")
        return redirect(url_for('datasets.index'))

    documents = DocumentJob.query.filter_by(dataset_job_id=dataset_id).all()
    return render_template('datasets/detail.html', job=job, documents=documents)


@bp.route('/<dataset_id>/process', methods=['POST'])
@login_required
def process_batch(dataset_id):
    """Trigger or resume batch processing for a dataset job."""
    job = DatasetJob.query.get_or_404(dataset_id)
    if job.user_id and job.user_id != current_user.id:
        return jsonify({'error': 'forbidden'}), 403

    if job.status == 'PROCESSING':
        return jsonify({'ok': True, 'message': 'Dataset is already processing.'})

    config = {}
    if job.config_json:
        try:
            config = json.loads(job.config_json)
        except Exception:
            pass

    app_obj = current_app._get_current_object()
    thread = threading.Thread(
        target=_run_batch_in_background,
        args=(app_obj, dataset_id, config),
        daemon=True
    )
    thread.start()

    return jsonify({'ok': True, 'dataset_id': dataset_id, 'message': 'Batch processing started.'})


@bp.route('/<dataset_id>/status', methods=['GET'])
@login_required
def get_status(dataset_id):
    """JSON API for real-time polling of batch progress and document statuses."""
    job = DatasetJob.query.get_or_404(dataset_id)
    if job.user_id and job.user_id != current_user.id:
        return jsonify({'error': 'forbidden'}), 403

    documents = DocumentJob.query.filter_by(dataset_job_id=dataset_id).all()
    docs_data = []
    for d in documents:
        docs_data.append({
            'id': d.id,
            'filename': d.filename,
            'status': d.status,
            'stage': d.stage,
            'progress': d.progress,
            'page_count': d.page_count,
            'canonical_records_count': d.canonical_records_count,
            'raw_qa_count': d.raw_qa_count,
            'accepted_qa_count': d.accepted_qa_count,
            'rejected_qa_count': d.rejected_qa_count,
            'error_message': d.error_message,
            'status_reason': d.status_reason
        })

    # Derive fallback / live aggregate counters from document jobs
    doc_pages = sum(d.page_count or 0 for d in documents)
    doc_records = sum(d.canonical_records_count or 0 for d in documents)
    doc_raw_qa = sum(d.raw_qa_count or 0 for d in documents)
    doc_accepted_qa = sum(d.accepted_qa_count or 0 for d in documents)
    doc_rejected_qa = sum(d.rejected_qa_count or 0 for d in documents)
    completed_doc_count = sum(1 for d in documents if d.status in ['COMPLETED', 'COMPLETED_WITH_WARNING'])
    failed_doc_count = sum(1 for d in documents if d.status == 'FAILED')

    total_pages = job.total_pages if (job.total_pages is not None and job.total_pages > 0) else doc_pages
    total_records = job.total_records if (job.total_records is not None and job.total_records > 0) else doc_records
    raw_qa_count = job.raw_qa_count if (job.raw_qa_count is not None and job.raw_qa_count > 0) else doc_raw_qa
    accepted_qa_count = job.accepted_qa_count if (job.accepted_qa_count is not None and job.accepted_qa_count > 0) else doc_accepted_qa
    rejected_qa_count = job.rejected_qa_count if (job.rejected_qa_count is not None and job.rejected_qa_count > 0) else doc_rejected_qa
    completed_documents = max(job.completed_documents or 0, completed_doc_count)
    failed_documents = max(job.failed_documents or 0, failed_doc_count)

    live_state = {}
    with BATCH_JOBS_LOCK:
        if dataset_id in BATCH_LIVE_STATUS:
            live_state = dict(BATCH_LIVE_STATUS[dataset_id])

    current_stage = live_state.get('stage')
    if not current_stage:
        active_docs = [d for d in job.documents if d.status == 'PROCESSING']
        if active_docs:
            current_stage = f"{active_docs[0].filename}: {active_docs[0].stage or 'Processing'}"
        else:
            current_stage = job.status

    live_progress = live_state.get('progress')
    if live_progress is None:
        if job.status in ['COMPLETED', 'PARTIAL_SUCCESS']:
            live_progress = 100
        elif job.status in ['FAILED', 'FAILED_AGGREGATION', 'FAILED_DEDUPLICATION', 'FAILED_SPLIT', 'FAILED_AUDIT', 'FAILED_EXPORT']:
            live_progress = 100
        elif job.status == 'QUEUED':
            live_progress = 0
        else:
            # Dynamic calculation from DocumentJob progress
            if job.documents and len(job.documents) > 0:
                doc_progs = [d.progress or 0 for d in job.documents]
                avg_doc_pct = sum(doc_progs) / len(job.documents)
                live_progress = min(int(5 + (avg_doc_pct / 100.0) * 45), 50)
            else:
                live_progress = 5

    return jsonify({
        'dataset_id': job.id,
        'name': job.name,
        'status': job.status,
        'status_reason': job.status_reason,
        'total_documents': job.total_documents,
        'completed_documents': completed_documents,
        'failed_documents': failed_documents,
        'live_stage': current_stage,
        'live_progress': live_progress,
        'documents': docs_data,
        'master_stats': {
            'is_processing': job.status == 'PROCESSING',
            'total_pages': total_pages,
            'total_records': total_records,
            'raw_qa_count': raw_qa_count,
            'accepted_qa_count': accepted_qa_count,
            'rejected_qa_count': rejected_qa_count,
            'duplicate_qa_count': job.duplicate_qa_count or 0,
            'train_count': job.train_count or 0,
            'val_count': job.val_count or 0,
            'test_count': job.test_count or 0
        }
    })


@bp.route('/<dataset_id>/stats', methods=['GET'])
@login_required
def get_stats(dataset_id):
    """Return aggregated metrics, source contribution table, and reports."""
    job = DatasetJob.query.get_or_404(dataset_id)
    if job.user_id and job.user_id != current_user.id:
        return jsonify({'error': 'forbidden'}), 403

    dataset_dir = os.path.join(current_app.root_path, '..', 'artifacts', 'datasets', dataset_id)
    report_file = os.path.join(dataset_dir, 'processing_report.json')
    split_file = os.path.join(dataset_dir, 'split_report.json')
    dedup_file = os.path.join(dataset_dir, 'dedup_report.json')
    manifest_file = os.path.join(dataset_dir, 'dataset_manifest.json')
    source_file = os.path.join(dataset_dir, 'source_manifest.json')
    quality_file = os.path.join(dataset_dir, 'quality_report.json')
    topic_file = os.path.join(dataset_dir, 'topic_coverage.json')
    source_cov_file = os.path.join(dataset_dir, 'source_coverage.json')

    report_data = {}
    split_data = {}
    dedup_data = {}
    manifest_data = {}
    source_data = {}
    quality_data = {}
    topic_data = {}
    source_cov_data = {}

    if os.path.exists(report_file):
        try:
            with open(report_file, 'r', encoding='utf-8') as f:
                report_data = json.load(f)
        except Exception:
            pass

    if os.path.exists(split_file):
        try:
            with open(split_file, 'r', encoding='utf-8') as f:
                split_data = json.load(f)
        except Exception:
            pass

    if os.path.exists(dedup_file):
        try:
            with open(dedup_file, 'r', encoding='utf-8') as f:
                dedup_data = json.load(f)
        except Exception:
            pass

    if os.path.exists(manifest_file):
        try:
            with open(manifest_file, 'r', encoding='utf-8') as f:
                manifest_data = json.load(f)
        except Exception:
            pass

    if os.path.exists(source_file):
        try:
            with open(source_file, 'r', encoding='utf-8') as f:
                source_data = json.load(f)
        except Exception:
            pass

    if os.path.exists(quality_file):
        try:
            with open(quality_file, 'r', encoding='utf-8') as f:
                quality_data = json.load(f)
        except Exception:
            pass

    if os.path.exists(topic_file):
        try:
            with open(topic_file, 'r', encoding='utf-8') as f:
                topic_data = json.load(f)
        except Exception:
            pass

    if os.path.exists(source_cov_file):
        try:
            with open(source_cov_file, 'r', encoding='utf-8') as f:
                source_cov_data = json.load(f)
        except Exception:
            pass

    documents = DocumentJob.query.filter_by(dataset_job_id=dataset_id).all()
    source_contribution = []
    doc_split_dist = split_data.get('document_distribution', {})

    for d in documents:
        doc_splits = doc_split_dist.get(d.filename, {})
        source_contribution.append({
            'document_id': d.id,
            'source': d.filename,
            'pages': d.page_count,
            'records': d.canonical_records_count,
            'raw_qa': d.raw_qa_count,
            'accepted': d.accepted_qa_count,
            'rejected': d.rejected_qa_count,
            'train': doc_splits.get('train', 0),
            'val': doc_splits.get('validation', 0),
            'test': doc_splits.get('test', 0),
            'status': d.status
        })

    doc_pages = sum(d.page_count or 0 for d in documents)
    doc_records = sum(d.canonical_records_count or 0 for d in documents)
    doc_raw_qa = sum(d.raw_qa_count or 0 for d in documents)
    doc_accepted_qa = sum(d.accepted_qa_count or 0 for d in documents)
    doc_rejected_qa = sum(d.rejected_qa_count or 0 for d in documents)
    completed_doc_count = sum(1 for d in documents if d.status in ['COMPLETED', 'COMPLETED_WITH_WARNING'])
    failed_doc_count = sum(1 for d in documents if d.status == 'FAILED')

    total_pages = job.total_pages if (job.total_pages is not None and job.total_pages > 0) else doc_pages
    total_records = job.total_records if (job.total_records is not None and job.total_records > 0) else doc_records
    raw_qa_count = job.raw_qa_count if (job.raw_qa_count is not None and job.raw_qa_count > 0) else doc_raw_qa
    accepted_qa_count = job.accepted_qa_count if (job.accepted_qa_count is not None and job.accepted_qa_count > 0) else doc_accepted_qa
    rejected_qa_count = job.rejected_qa_count if (job.rejected_qa_count is not None and job.rejected_qa_count > 0) else doc_rejected_qa
    completed_documents = max(job.completed_documents or 0, completed_doc_count)
    failed_documents = max(job.failed_documents or 0, failed_doc_count)

    return jsonify({
        'ready': job.status in ['COMPLETED', 'PARTIAL_SUCCESS'],
        'status': job.status,
        'status_reason': job.status_reason,
        'total_documents': job.total_documents,
        'completed_documents': completed_documents,
        'failed_documents': failed_documents,
        'total_pages': total_pages,
        'total_records': total_records,
        'raw_qa_count': raw_qa_count,
        'accepted_qa_count': accepted_qa_count,
        'rejected_qa_count': rejected_qa_count,
        'duplicate_qa_count': job.duplicate_qa_count or 0,
        'train_count': job.train_count or 0,
        'val_count': job.val_count or 0,
        'test_count': job.test_count or 0,
        'source_contribution': source_contribution,
        'report': report_data,
        'split_report': split_data,
        'dedup_report': dedup_data,
        'manifest': manifest_data,
        'source_manifest': source_data,
        'quality_report': quality_data,
        'topic_coverage': topic_data,
        'source_coverage': source_cov_data,
        'reduction_flow': report_data.get('reduction_flow') or dedup_data.get('reduction_flow', {})
    })


@bp.route('/<dataset_id>/documents/<doc_id>', methods=['GET'])
@login_required
def get_document_details(dataset_id, doc_id):
    """Return extracted details and artifacts for a single document within a dataset batch."""
    job = DatasetJob.query.get_or_404(dataset_id)
    if job.user_id and job.user_id != current_user.id:
        return jsonify({'error': 'forbidden'}), 403

    doc = DocumentJob.query.filter_by(id=doc_id, dataset_job_id=dataset_id).first_or_404()
    dataset_dir = os.path.join(current_app.root_path, '..', 'artifacts', 'datasets', dataset_id)
    doc_dir = os.path.join(dataset_dir, 'documents', doc_id)

    records = []
    rec_file = os.path.join(doc_dir, 'canonical_records.json')
    if os.path.exists(rec_file):
        try:
            with open(rec_file, 'r', encoding='utf-8') as f:
                records = json.load(f)
        except Exception:
            pass

    markdown_text = ""
    md_file = os.path.join(doc_dir, 'canonical_document.md')
    if os.path.exists(md_file):
        try:
            with open(md_file, 'r', encoding='utf-8') as f:
                markdown_text = f.read()
        except Exception:
            pass

    tables = []
    tabs_dir = os.path.join(doc_dir, 'tables')
    if os.path.exists(tabs_dir):
        for fname in os.listdir(tabs_dir):
            if fname.endswith('.json'):
                try:
                    with open(os.path.join(tabs_dir, fname), 'r', encoding='utf-8') as f:
                        tables.append(json.load(f))
                except Exception:
                    pass

    return jsonify({
        'document_id': doc.id,
        'filename': doc.filename,
        'status': doc.status,
        'status_reason': doc.status_reason,
        'page_count': doc.page_count,
        'canonical_records': records,
        'canonical_records_count': len(records),
        'markdown': markdown_text,
        'tables': tables,
        'tables_count': len(tables)
    })


@bp.route('/<dataset_id>/examples', methods=['GET'])
@login_required
def get_examples(dataset_id):
    """Paginated JSONL reader for master train/val/test splits."""
    job = DatasetJob.query.get_or_404(dataset_id)
    if job.user_id and job.user_id != current_user.id:
        return jsonify({'error': 'forbidden'}), 403

    split = (request.args.get('split') or 'train').lower()
    if split not in ['train', 'validation', 'test', 'rejected']:
        split = 'train'

    try:
        page = max(1, int(request.args.get('page', 1)))
        per_page = max(1, min(50, int(request.args.get('per_page', 10))))
    except ValueError:
        page, per_page = 1, 10

    dataset_dir = os.path.join(current_app.root_path, '..', 'artifacts', 'datasets', dataset_id)
    target_file = os.path.join(dataset_dir, f"{split}.jsonl")
    if not os.path.exists(target_file):
        return jsonify({'examples': [], 'items': [], 'total': 0, 'page': page, 'per_page': per_page, 'total_pages': 1})

    records = []
    try:
        with open(target_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    except Exception:
        pass

    total = len(records)
    total_pages = max(1, (total + per_page - 1) // per_page)
    start_idx = (page - 1) * per_page
    end_idx = start_idx + per_page
    slice_items = records[start_idx:end_idx]

    return jsonify({
        'split': split,
        'examples': slice_items,
        'items': slice_items,
        'total': total,
        'total_count': total,
        'page': page,
        'per_page': per_page,
        'total_pages': total_pages
    })


@bp.route('/<dataset_id>/review', methods=['GET'])
@login_required
def get_review_queue(dataset_id):
    """Return master human review queue."""
    job = DatasetJob.query.get_or_404(dataset_id)
    if job.user_id and job.user_id != current_user.id:
        return jsonify({'error': 'forbidden'}), 403

    dataset_dir = os.path.join(current_app.root_path, '..', 'artifacts', 'datasets', dataset_id)
    review_file = os.path.join(dataset_dir, 'review.jsonl')
    if not os.path.exists(review_file):
        return jsonify({'items': [], 'count': 0})

    items = []
    try:
        with open(review_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    if 'question' not in item:
                        item['question'] = item.get('user_question', '')
                    if 'answer' not in item:
                        item['answer'] = item.get('assistant_answer', '')
                    items.append(item)
    except Exception:
        pass

    return jsonify({'items': items, 'count': len(items)})


@bp.route('/<dataset_id>/review/<example_id>', methods=['POST'])
@login_required
def post_review_action(dataset_id, example_id):
    """Apply Accept, Reject, or Edit decision on an example in the master review queue."""
    job = DatasetJob.query.get_or_404(dataset_id)
    if job.user_id and job.user_id != current_user.id:
        return jsonify({'error': 'forbidden'}), 403

    data = request.get_json(silent=True) or {}
    action = data.get('action', '').upper()
    if action not in ['ACCEPT', 'REJECT', 'EDIT']:
        return jsonify({'error': 'Action must be ACCEPT, REJECT, or EDIT'}), 400

    dataset_dir = os.path.join(current_app.root_path, '..', 'artifacts', 'datasets', dataset_id)
    review_file = os.path.join(dataset_dir, 'review.jsonl')
    if not os.path.exists(review_file):
        return jsonify({'error': 'Review queue file not found'}), 404

    updated_items = []
    found = False
    with open(review_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                if item.get('example_id') == example_id:
                    item['status'] = action
                    item['decision'] = 'accepted' if action == 'ACCEPT' else ('rejected' if action == 'REJECT' else 'edited')
                    if action == 'EDIT':
                        new_ans = data.get('edited_answer') or data.get('answer')
                        if new_ans:
                            item['assistant_answer'] = new_ans
                            item['answer'] = new_ans
                        new_q = data.get('edited_question') or data.get('question')
                        if new_q:
                            item['user_question'] = new_q
                            item['question'] = new_q
                    found = True
                updated_items.append(item)

    if not found:
        return jsonify({'error': f'Example {example_id} not found in review queue'}), 404

    with open(review_file, 'w', encoding='utf-8') as f:
        for it in updated_items:
            f.write(json.dumps(it, ensure_ascii=False) + '\n')

    # Sync review.csv
    try:
        import csv
        csv_file = os.path.join(dataset_dir, 'review.csv')
        with open(csv_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["example_id", "document_id", "source", "category", "pages", "user_question", "assistant_answer", "status"])
            for it in updated_items:
                p_str = ",".join(str(p) for p in it.get('pages', []))
                writer.writerow([
                    it.get('example_id', ''),
                    it.get('document_id', ''),
                    it.get('source', ''),
                    it.get('category', ''),
                    p_str,
                    it.get('user_question') or it.get('question', ''),
                    it.get('assistant_answer') or it.get('answer', ''),
                    it.get('status', '')
                ])
    except Exception:
        pass

    return jsonify({'ok': True, 'example_id': example_id, 'action': action})


@bp.route('/<dataset_id>/download/<artifact_name>', methods=['GET'])
@login_required
def download_artifact(dataset_id, artifact_name):
    """Download master dataset artifacts or per-document artifacts."""
    job = DatasetJob.query.get_or_404(dataset_id)
    if job.user_id and job.user_id != current_user.id:
        return jsonify({'error': 'forbidden'}), 403

    allowed_master_artifacts = {
        'train.jsonl': 'train.jsonl',
        'validation.jsonl': 'validation.jsonl',
        'test.jsonl': 'test.jsonl',
        'rejected.jsonl': 'rejected.jsonl',
        'dataset_manifest.json': 'dataset_manifest.json',
        'processing_report.json': 'processing_report.json',
        'source_manifest.json': 'source_manifest.json',
        'dedup_report.json': 'dedup_report.json',
        'split_report.json': 'split_report.json',
        'quality_report.json': 'quality_report.json',
        'topic_coverage.json': 'topic_coverage.json',
        'source_coverage.json': 'source_coverage.json',
        'review.jsonl': 'review.jsonl',
        'review.csv': 'review.csv'
    }

    doc_id = request.args.get('document_id')
    dataset_dir = os.path.abspath(os.path.join(current_app.root_path, '..', 'artifacts', 'datasets', dataset_id))

    if doc_id:
        # Document-level artifact download
        doc_dir = os.path.abspath(os.path.join(dataset_dir, 'documents', doc_id))
        target_path = os.path.abspath(os.path.join(doc_dir, artifact_name))
        if not target_path.startswith(doc_dir):
            return jsonify({'error': 'Access denied'}), 403
    else:
        # Master artifact download
        if artifact_name not in allowed_master_artifacts:
            return jsonify({'error': 'Invalid master artifact requested'}), 400
        target_path = os.path.abspath(os.path.join(dataset_dir, allowed_master_artifacts[artifact_name]))
        if not target_path.startswith(dataset_dir):
            return jsonify({'error': 'Access denied'}), 403

    if not os.path.exists(target_path):
        return jsonify({'error': f'Artifact {artifact_name} not found'}), 404

    safe_name = re.sub(r'[^\w\-_\.]', '_', job.name)[:30]
    out_name = f"{safe_name}_{artifact_name}"

    return send_file(
        target_path,
        as_attachment=True,
        download_name=out_name
    )


@bp.route('/<dataset_id>/retry/<doc_id>', methods=['POST'])
@login_required
def retry_document(dataset_id, doc_id):
    """Retry an individual failed document within a dataset batch."""
    job = DatasetJob.query.get_or_404(dataset_id)
    if job.user_id and job.user_id != current_user.id:
        return jsonify({'error': 'forbidden'}), 403

    doc = DocumentJob.query.filter_by(id=doc_id, dataset_job_id=dataset_id).first_or_404()
    doc.status = 'QUEUED'
    doc.stage = 'Queued for retry'
    doc.progress = 0
    doc.error_message = None
    db.session.commit()

    # Trigger batch runner to re-run and reassemble
    config = {}
    if job.config_json:
        try:
            config = json.loads(job.config_json)
        except Exception:
            pass

    app_obj = current_app._get_current_object()
    thread = threading.Thread(
        target=_run_batch_in_background,
        args=(app_obj, dataset_id, config),
        daemon=True
    )
    thread.start()

    return jsonify({'ok': True, 'message': f'Document {doc.filename} queued for retry.'})


@bp.route('/<dataset_id>/resume', methods=['POST'])
@bp.route('/<dataset_id>/retry_aggregation', methods=['POST'])
@login_required
def resume_dataset(dataset_id):
    """Resume an existing dataset batch from completed document artifacts without re-running document OCR/extraction."""
    job = DatasetJob.query.get_or_404(dataset_id)
    if job.user_id and job.user_id != current_user.id:
        return jsonify({'error': 'forbidden'}), 403

    job.status = 'QUEUED'
    job.status_reason = 'Resuming batch dataset aggregation...'
    db.session.commit()

    config = {}
    if job.config_json:
        try:
            config = json.loads(job.config_json)
        except Exception:
            pass

    app_obj = current_app._get_current_object()
    thread = threading.Thread(
        target=_run_batch_in_background,
        args=(app_obj, dataset_id, config),
        daemon=True
    )
    thread.start()

    return jsonify({'ok': True, 'message': f"Dataset '{job.name}' queued for resumption."})



@bp.route('/<dataset_id>/delete', methods=['POST', 'DELETE'])
@login_required
def delete_dataset(dataset_id):
    """
    Deletes a DatasetJob, its associated DocumentJob rows, its artifact directory,
    and uploaded files.
    """
    job = DatasetJob.query.get_or_404(dataset_id)
    if job.user_id and job.user_id != current_user.id:
        return jsonify({'error': 'Forbidden: You do not own this dataset.'}), 403

    dataset_name = job.name

    # 1. Clean up in-memory live status
    with BATCH_JOBS_LOCK:
        BATCH_LIVE_STATUS.pop(dataset_id, None)

    # 2. Remove artifacts directory
    artifacts_dir = os.path.join(current_app.root_path, '..', 'artifacts', 'datasets', dataset_id)
    if os.path.exists(artifacts_dir):
        try:
            shutil.rmtree(artifacts_dir)
        except Exception as e:
            current_app.logger.warning(f"Failed to remove artifact dir {artifacts_dir}: {e}")

    # 3. Remove uploads directory
    uploads_dir = os.path.join(current_app.config.get('UPLOAD_FOLDER', ''), 'datasets', dataset_id)
    if os.path.exists(uploads_dir):
        try:
            shutil.rmtree(uploads_dir)
        except Exception as e:
            current_app.logger.warning(f"Failed to remove uploads dir {uploads_dir}: {e}")

    # 4. Delete from DB (cascades to DocumentJob rows)
    db.session.delete(job)
    db.session.commit()

    if request.is_json or request.headers.get('Accept') == 'application/json' or request.method == 'DELETE':
        return jsonify({
            'ok': True,
            'message': f"Dataset '{dataset_name}' deleted successfully.",
            'dataset_id': dataset_id
        }), 200

    flash(f"Dataset '{dataset_name}' has been deleted.", "success")
    return redirect(url_for('datasets.index'))
