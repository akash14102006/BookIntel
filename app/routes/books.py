import os
import re
import uuid
import json
import threading
import io
from flask import Blueprint, render_template, request, redirect, url_for, flash, current_app, Response, jsonify, send_file
from flask_login import login_required, current_user
from werkzeug.utils import secure_filename
from app.models import Book, Summary, db
from app.forms import UploadBookForm
from app.utils import build_quiz_questions

bp = Blueprint('books', __name__)


def _normalize_title(raw_value):
    text = (raw_value or '').strip()
    if not text:
        return ''
    return ' '.join(text.replace('_', ' ').replace('-', ' ').split())


def _process_book_in_background(app, book_id, selected_summary_types):
    with app.app_context():
        from app.utils import process_book

        try:
            ok = process_book(book_id, selected_summary_types)
            if not ok:
                book = Book.query.get(book_id)
                if book and book.processing_status != 'failed':
                    book.processing_status = 'failed'
                    book.processing_progress = 100
                    book.processing_error = 'Processing failed: unable to generate summaries.'
                    db.session.commit()
        except Exception as exc:
            book = Book.query.get(book_id)
            if book:
                book.processing_status = 'failed'
                book.processing_progress = 100
                book.processing_error = str(exc)
                db.session.commit()

@bp.route('/dashboard', methods=['GET'])
@login_required
def dashboard():
    books = Book.query.filter_by(user_id=current_user.id).order_by(Book.upload_date.desc()).all()
    total_words = sum(len((book.extracted_text or '').split()) for book in books)
    stats = {
        'books': len(books),
        'words': total_words,
    }
    return render_template('dashboard.html', books=books, stats=stats)

@bp.route('/upload', methods=['GET', 'POST'])
@login_required
def upload():
    form = UploadBookForm()
    if form.validate_on_submit():
        selected_summary_types = form.summary_types.data or ['short', 'detailed', 'bullets']
        # Ensure upload directory exists
        if not os.path.exists(current_app.config['UPLOAD_FOLDER']):
            os.makedirs(current_app.config['UPLOAD_FOLDER'])

        if form.file.data:
            filename = secure_filename(form.file.data.filename)
            file_path = os.path.join(current_app.config['UPLOAD_FOLDER'], filename)
            form.file.data.save(file_path)
        else:
            filename = f"abstract_{uuid.uuid4().hex}.txt"
            file_path = os.path.join(current_app.config['UPLOAD_FOLDER'], filename)
            with open(file_path, 'w', encoding='utf-8') as handle:
                handle.write((form.abstract_text.data or '').strip())

        title = _normalize_title(form.title.data)
        if not title:
            if form.file.data and filename:
                title = _normalize_title(os.path.splitext(filename)[0])
            else:
                abstract = (form.abstract_text.data or '').strip()
                first_line = abstract.splitlines()[0] if abstract else ''
                title = _normalize_title(first_line[:80]) or 'Untitled Document'

        new_book = Book(
            title=title,
            author=(form.author.data or '').strip() or None,
            file_path=filename,
            user_id=current_user.id,
            processing_status='queued',
            processing_progress=0
        )
        db.session.add(new_book)
        db.session.commit()

        # --- START PROCESSING ASYNC ---
        app_obj = current_app._get_current_object()
        worker = threading.Thread(
            target=_process_book_in_background,
            args=(app_obj, new_book.id, selected_summary_types),
            daemon=True,
        )
        worker.start()

        flash('Book uploaded successfully. AI processing has started in background.', 'success')

        return redirect(url_for('books.dashboard'))
    return render_template('upload.html', title='Upload Book', form=form)

@bp.route('/<int:book_id>')
@login_required
def view_book(book_id):
    book = Book.query.get_or_404(book_id)
    if book.user_id and book.user_id != current_user.id:
        flash('You are not allowed to access this document.', 'danger')
        return redirect(url_for('books.dashboard'))

    summary_map = {}
    for item in book.summaries:
        key = (item.parameters or '').strip().lower()
        if key in ['short', 'medium', 'detailed', 'bullets', 'mindmap']:
            summary_map[key] = item

    mindmap_nodes = []
    mindmap_data = {'root': 'Document Concepts', 'children': []}
    mindmap_payload = summary_map.get('mindmap')
    if mindmap_payload:
        try:
            parsed = json.loads(mindmap_payload.summary_text)
            mindmap_data = parsed if isinstance(parsed, dict) else mindmap_data
            mindmap_nodes = mindmap_data.get('children', [])
        except (json.JSONDecodeError, AttributeError):
            mindmap_nodes = []

    # Build quiz questions from the detailed summary, falling back to short summary
    # or extracted text when needed.
    quiz_source = None
    if summary_map.get('detailed'):
        quiz_source = summary_map['detailed'].summary_text
    elif summary_map.get('short'):
        quiz_source = summary_map['short'].summary_text
    else:
        quiz_source = book.extracted_text or ''

    quiz_questions = build_quiz_questions(quiz_source, num_questions=5)

    return render_template(
        'view_book.html',
        book=book,
        summary_map=summary_map,
        mindmap_nodes=mindmap_nodes,
        mindmap_data=mindmap_data,
        quiz_questions=quiz_questions,
    )


@bp.route('/<int:book_id>/regenerate', methods=['POST'])
@login_required
def regenerate_book(book_id):
    book = Book.query.get_or_404(book_id)
    if book.user_id and book.user_id != current_user.id:
        flash('You are not allowed to regenerate this document.', 'danger')
        return redirect(url_for('books.dashboard'))

    book.processing_status = 'queued'
    book.processing_progress = 0
    book.processing_error = None
    book.processed = False
    db.session.commit()

    app_obj = current_app._get_current_object()
    worker = threading.Thread(
        target=_process_book_in_background,
        args=(app_obj, book.id, ['short', 'medium', 'detailed', 'bullets', 'mindmap']),
        daemon=True,
    )
    worker.start()

    flash('Summary regeneration started.', 'success')
    return redirect(url_for('books.view_book', book_id=book.id))

@bp.route('/<int:book_id>/delete', methods=['POST'])
@login_required
def delete_book(book_id):
    book = Book.query.get_or_404(book_id)
    if book.user_id and book.user_id != current_user.id:
        flash('You are not allowed to delete this document.', 'danger')
        return redirect(url_for('books.dashboard'))
    
    # Optionally delete the file from the filesystem too
    # file_path = os.path.join(current_app.config['UPLOAD_FOLDER'], book.file_path)
    # if os.path.exists(file_path):
    #     os.remove(file_path)

    Summary.query.filter_by(book_id=book.id).delete()
    db.session.delete(book)
    db.session.commit()
    flash('Book deleted successfully!', 'success')
    return redirect(url_for('books.dashboard'))

@bp.route('/search')
@login_required
def search():
    query = request.args.get('q')
    if query:
        books = Book.query.filter(
            Book.user_id == current_user.id,
            (Book.title.contains(query) | Book.author.contains(query))
        ).all()
    else:
        books = Book.query.filter_by(user_id=current_user.id).all()
    total_words = sum(len((book.extracted_text or '').split()) for book in books)
    stats = {
        'books': len(books),
        'words': total_words,
    }
    return render_template('dashboard.html', books=books, stats=stats)


@bp.route('/my-books')
@login_required
def my_books():
    books = Book.query.filter_by(user_id=current_user.id).order_by(Book.upload_date.desc()).all()
    return render_template('my_books.html', books=books)


@bp.route('/<int:book_id>/download')
@login_required
def download_summary(book_id):
    book = Book.query.get_or_404(book_id)
    if book.user_id and book.user_id != current_user.id:
        flash('You are not allowed to download this document.', 'danger')
        return redirect(url_for('books.dashboard'))

    if not book.summaries:
        if book.processing_status != 'completed':
            return Response(
                'Summary is still processing. Please wait and retry download from the book page.',
                mimetype='text/plain'
            )

    summary_by_type = {
        (row.parameters or '').lower(): row.summary_text
        for row in Summary.query.filter_by(book_id=book.id).all()
    }

    export_format = (request.args.get('format') or 'txt').lower()

    lines = [
        f"Title: {book.title}",
        f"Author: {book.author or 'Not provided'}",
        "",
        "=== Short Summary ===",
        summary_by_type.get('short', 'Not available'),
        "",
        "=== Detailed Summary ===",
        summary_by_type.get('detailed', 'Not available'),
        "",
        "=== Bullet Points ===",
        summary_by_type.get('bullets', 'Not available'),
        "",
        "=== Mindmap Concepts ===",
        summary_by_type.get('mindmap', 'Not available')
    ]
    payload = "\n".join(lines)

    safe_name = book.title.replace(' ', '_')

    if export_format == 'pdf':
        try:
            from reportlab.lib.pagesizes import A4
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, ListFlowable, ListItem
            from reportlab.lib.enums import TA_LEFT

            buffer = io.BytesIO()
            doc = SimpleDocTemplate(
                buffer,
                pagesize=A4,
                rightMargin=40,
                leftMargin=40,
                topMargin=60,
                bottomMargin=50,
            )

            styles = getSampleStyleSheet()
            title_style = styles["Title"]
            heading_style = styles["Heading2"]
            body_style = ParagraphStyle(
                name="Body",
                parent=styles["BodyText"],
                alignment=TA_LEFT,
                fontSize=11,
                leading=15,
            )

            story = []

            # Title and metadata
            story.append(Paragraph(f"Summary Report: {book.title}", title_style))
            story.append(Paragraph(f"Author: {book.author or 'Not provided'}", body_style))
            story.append(Spacer(1, 16))

            short_text = summary_by_type.get("short", "Not available") or "Not available"
            detailed_text = summary_by_type.get("detailed", "Not available") or "Not available"

            # Short summary section
            story.append(Paragraph("Short Summary", heading_style))
            story.append(Paragraph(short_text.replace("\n", "<br/>"), body_style))
            story.append(Spacer(1, 14))

            # Detailed summary section
            story.append(Paragraph("Detailed Summary", heading_style))
            story.append(Paragraph(detailed_text.replace("\n", "<br/>"), body_style))
            story.append(Spacer(1, 14))

            # Bullet points section
            raw_bullets = summary_by_type.get("bullets", "") or ""
            normalized_bullets = raw_bullets.replace("≡", "\n")
            bullet_lines = []
            for raw_line in normalized_bullets.splitlines():
                clean = raw_line.replace("■", " ").strip(" -•\t")
                if clean:
                    bullet_lines.append(clean)

            if bullet_lines:
                story.append(Paragraph("Bullet Points", heading_style))
                items = []
                for text in bullet_lines:
                    items.append(ListItem(Paragraph(text, body_style), leftIndent=4))
                story.append(ListFlowable(items, bulletType="bullet"))
                story.append(Spacer(1, 14))

            # Mindmap concepts as a simple highlighted list of concept names.
            mindmap_pretty = None
            raw_mindmap = summary_by_type.get("mindmap")
            if raw_mindmap:
                try:
                    parsed_mm = json.loads(raw_mindmap)
                    names = [child.get("name") for child in parsed_mm.get("children", []) if child.get("name")]
                    if names:
                        mindmap_pretty = ", ".join(names)
                except Exception:
                    mindmap_pretty = None

            if mindmap_pretty:
                story.append(Paragraph("Mindmap Concepts", heading_style))
                story.append(Paragraph(mindmap_pretty, body_style))

            doc.build(story)
            buffer.seek(0)
            return send_file(
                buffer,
                as_attachment=True,
                download_name=f'{safe_name}_summary.pdf',
                mimetype='application/pdf'
            )
        except Exception:
            export_format = 'txt'

    if export_format == 'docx':
        try:
            from docx import Document

            doc = Document()
            doc.add_heading(f'Summary Report: {book.title}', level=1)
            for line in payload.split('\n'):
                doc.add_paragraph(line)
            buffer = io.BytesIO()
            doc.save(buffer)
            buffer.seek(0)
            return send_file(
                buffer,
                as_attachment=True,
                download_name=f'{safe_name}_summary.docx',
                mimetype='application/vnd.openxmlformats-officedocument.wordprocessingml.document'
            )
        except Exception:
            export_format = 'txt'

    return Response(
        payload,
        mimetype='text/plain',
        headers={
            'Content-Disposition': f'attachment; filename={safe_name}_summary.txt'
        }
    )


@bp.route('/<int:book_id>/status')
@login_required
def book_status(book_id):
    book = Book.query.get_or_404(book_id)
    if book.user_id and book.user_id != current_user.id:
        return jsonify({'error': 'forbidden'}), 403

    return jsonify({
        'book_id': book.id,
        'status': book.processing_status or 'queued',
        'progress': book.processing_progress or 0,
        'processed': bool(book.processed),
        'error': book.processing_error,
    })


# ==============================================================================
# FINE-TUNING PIPELINE BACKEND INTEGRATION
# ==============================================================================

FINETUNING_JOBS = {}


def _get_book_doc_id_and_dir(book):
    upload_folder = current_app.config['UPLOAD_FOLDER']
    full_pdf_path = os.path.join(upload_folder, book.file_path)
    if not os.path.exists(full_pdf_path):
        return None, None, None, None

    from app.services.dataset_pipeline.pipeline_runner import DatasetPipelineRunner
    file_hash = DatasetPipelineRunner.compute_sha256(full_pdf_path)
    doc_id = f"doc_{file_hash[:12]}"
    artifacts_base = os.path.join(current_app.root_path, '..', 'artifacts', 'documents')
    doc_dir = os.path.abspath(os.path.join(artifacts_base, doc_id))
    file_size = os.path.getsize(full_pdf_path)
    return doc_id, file_hash, doc_dir, file_size


def _run_finetuning_background(app, book_id, pdf_path, policy_str, device_str):
    with app.app_context():
        try:
            from app.services.dataset_pipeline.pipeline_runner import DatasetPipelineRunner
            from app.services.dataset_pipeline.pdf_analyzer import OCRPolicy

            FINETUNING_JOBS[book_id] = {
                'status': 'running',
                'stage': 'PDF Analysis',
                'progress': 10,
                'error': None
            }

            def on_progress(stage_name: str, pct: int):
                if book_id in FINETUNING_JOBS:
                    FINETUNING_JOBS[book_id]['stage'] = stage_name
                    FINETUNING_JOBS[book_id]['progress'] = pct

            policy = OCRPolicy(policy_str)
            runner = DatasetPipelineRunner(
                output_base_dir=os.path.join(app.root_path, '..', 'artifacts', 'documents'),
                ocr_policy=policy,
                ocr_device=device_str
            )

            report = runner.run_pipeline(pdf_path, progress_callback=on_progress)

            FINETUNING_JOBS[book_id] = {
                'status': 'completed',
                'stage': 'Ready',
                'progress': 100,
                'report': report,
                'error': None
            }
        except Exception as e:
            FINETUNING_JOBS[book_id] = {
                'status': 'failed',
                'stage': 'Failed',
                'progress': 100,
                'error': str(e)
            }


@bp.route('/<int:book_id>/finetuning/process', methods=['POST'])
@login_required
def finetuning_process(book_id):
    book = Book.query.get_or_404(book_id)
    if book.user_id and book.user_id != current_user.id:
        return jsonify({'error': 'forbidden'}), 403

    doc_id, file_hash, doc_dir, file_size = _get_book_doc_id_and_dir(book)
    if not doc_dir:
        return jsonify({'error': 'Source file not found'}), 404

    payload = request.get_json(silent=True) or {}
    policy_str = payload.get('policy', 'AUTO').upper()
    if policy_str not in ['AUTO', 'FORCE', 'DISABLE']:
        policy_str = 'AUTO'
    device_str = payload.get('device', 'cpu').lower()
    if device_str not in ['cpu', 'cuda', 'gpu']:
        device_str = 'cpu'

    full_pdf_path = os.path.join(current_app.config['UPLOAD_FOLDER'], book.file_path)

    app_obj = current_app._get_current_object()
    worker = threading.Thread(
        target=_run_finetuning_background,
        args=(app_obj, book.id, full_pdf_path, policy_str, device_str),
        daemon=True,
    )
    worker.start()

    return jsonify({
        'ok': True,
        'message': 'Fine-tuning dataset generation started in background.',
        'doc_id': doc_id
    })


@bp.route('/<int:book_id>/finetuning/status')
@login_required
def finetuning_status(book_id):
    book = Book.query.get_or_404(book_id)
    if book.user_id and book.user_id != current_user.id:
        return jsonify({'error': 'forbidden'}), 403

    doc_id, file_hash, doc_dir, file_size = _get_book_doc_id_and_dir(book)
    if not doc_dir:
        return jsonify({'status': 'idle', 'progress': 0, 'stage': 'Source missing', 'ready': False})

    # 1. Check live running job
    if book_id in FINETUNING_JOBS:
        job = FINETUNING_JOBS[book_id]
        return jsonify({
            'doc_id': doc_id,
            'file_hash': file_hash,
            'status': job.get('status', 'running'),
            'stage': job.get('stage', 'Processing'),
            'progress': job.get('progress', 0),
            'error': job.get('error'),
            'ready': job.get('status') == 'completed'
        })

    # 2. Check disk artifacts
    report_file = os.path.join(doc_dir, 'processing_report.json')
    if os.path.exists(report_file):
        try:
            with open(report_file, 'r', encoding='utf-8') as f:
                rep = json.load(f)
            rep_status = rep.get('status', 'completed')
            rep_reason = rep.get('status_reason', '')
            rep_warnings = rep.get('warnings', [])
        except Exception:
            rep_status = 'completed'
            rep_reason = ''
            rep_warnings = []
        return jsonify({
            'doc_id': doc_id,
            'file_hash': file_hash,
            'status': rep_status,
            'status_reason': rep_reason,
            'warnings': rep_warnings,
            'stage': 'Ready' if rep_status != 'EMPTY_EXTRACTION' else 'Empty Extraction',
            'progress': 100,
            'ready': rep_status in ['SUCCESS', 'SUCCESS_WITH_WARNING', 'completed']
        })

    return jsonify({
        'doc_id': doc_id,
        'file_hash': file_hash,
        'status': 'idle',
        'stage': 'Not started',
        'progress': 0,
        'ready': False
    })


@bp.route('/<int:book_id>/finetuning/stats')
@login_required
def finetuning_stats(book_id):
    book = Book.query.get_or_404(book_id)
    if book.user_id and book.user_id != current_user.id:
        return jsonify({'error': 'forbidden'}), 403

    doc_id, file_hash, doc_dir, file_size = _get_book_doc_id_and_dir(book)
    if not doc_dir:
        return jsonify({'ready': False, 'error': 'Document not found'}), 404

    report_file = os.path.join(doc_dir, 'processing_report.json')
    manifest_file = os.path.join(doc_dir, 'dataset_manifest.json')

    if not (os.path.exists(report_file) and os.path.exists(manifest_file)):
        return jsonify({
            'ready': False,
            'doc_id': doc_id,
            'file_hash': file_hash,
            'file_size': file_size,
            'filename': book.file_path,
            'total_pages': 0,
            'tables_detected': 0,
            'canonical_records': 0,
            'text_elements': 0,
            'training_examples': 0,
            'validation_examples': 0,
            'test_examples': 0,
            'rejected_examples': 0,
            'duplicate_examples': 0
        })

    try:
        with open(report_file, 'r', encoding='utf-8') as f:
            report_data = json.load(f)
        with open(manifest_file, 'r', encoding='utf-8') as f:
            manifest_data = json.load(f)

        train_cnt = manifest_data.get('train_examples') or manifest_data.get('train_count') or report_data.get('train_examples', 0)
        val_cnt = manifest_data.get('validation_examples') or manifest_data.get('val_count') or report_data.get('validation_examples', 0)
        test_cnt = manifest_data.get('test_examples') or manifest_data.get('test_count') or report_data.get('test_examples', 0)
        rej_cnt = manifest_data.get('rejected_examples') or manifest_data.get('rejected_count') or report_data.get('rejected_examples', 0)
        pages_covered = manifest_data.get('pages_covered', [])
        pages_cnt = report_data.get('pages_total', len(pages_covered) if isinstance(pages_covered, list) else 0)
        tables_cnt = manifest_data.get('tables_covered', report_data.get('tables_detected', 0))
        dup_cnt = report_data.get('duplicates_removed', 0)
        canon_records = report_data.get('canonical_records', 0)
        elem_cnt = canon_records or report_data.get('elements_count', 0) or (train_cnt + val_cnt + test_cnt)
        status_val = report_data.get('status', 'completed')
        status_reason = report_data.get('status_reason', '')
        warnings_val = report_data.get('warnings', [])
        diagnostics_val = report_data.get('diagnostics', {})

        return jsonify({
            'ready': True,
            'doc_id': doc_id,
            'file_hash': file_hash,
            'file_size': file_size,
            'filename': book.file_path,
            'total_pages': pages_cnt,
            'tables_detected': tables_cnt,
            'canonical_records': canon_records,
            'text_elements': elem_cnt,
            'training_examples': train_cnt,
            'validation_examples': val_cnt,
            'test_examples': test_cnt,
            'rejected_examples': rej_cnt,
            'duplicate_examples': dup_cnt,
            'status': status_val,
            'status_reason': status_reason,
            'warnings': warnings_val,
            'diagnostics': diagnostics_val,
            'report': report_data,
            'manifest': manifest_data
        })
    except Exception as e:
        return jsonify({'ready': False, 'error': str(e)}), 500



@bp.route('/<int:book_id>/finetuning/document')
@login_required
def finetuning_document(book_id):
    book = Book.query.get_or_404(book_id)
    if book.user_id and book.user_id != current_user.id:
        return jsonify({'error': 'forbidden'}), 403

    doc_id, file_hash, doc_dir, file_size = _get_book_doc_id_and_dir(book)
    if not doc_dir:
        return jsonify({'error': 'Document not found'}), 404

    md_file = os.path.join(doc_dir, 'canonical_document.md')
    if not os.path.exists(md_file):
        return jsonify({'ready': False, 'markdown': ''})

    with open(md_file, 'r', encoding='utf-8') as f:
        md_text = f.read()

    return jsonify({'ready': True, 'markdown': md_text})


@bp.route('/<int:book_id>/finetuning/tables')
@login_required
def finetuning_tables(book_id):
    book = Book.query.get_or_404(book_id)
    if book.user_id and book.user_id != current_user.id:
        return jsonify({'error': 'forbidden'}), 403

    doc_id, file_hash, doc_dir, file_size = _get_book_doc_id_and_dir(book)
    if not doc_dir:
        return jsonify({'tables': []})

    tables_dir = os.path.join(doc_dir, 'tables')
    if not os.path.exists(tables_dir):
        return jsonify({'tables': []})

    tables = []
    for fname in os.listdir(tables_dir):
        if fname.endswith('.json'):
            fpath = os.path.join(tables_dir, fname)
            try:
                with open(fpath, 'r', encoding='utf-8') as f:
                    tables.append(json.load(f))
            except Exception:
                pass

    tables.sort(key=lambda t: (t.get('page_number', 0), t.get('table_id', '')))
    return jsonify({'tables': tables, 'count': len(tables)})


@bp.route('/<int:book_id>/finetuning/examples')
@login_required
def finetuning_examples(book_id):
    book = Book.query.get_or_404(book_id)
    if book.user_id and book.user_id != current_user.id:
        return jsonify({'error': 'forbidden'}), 403

    split = (request.args.get('split') or 'train').lower()
    if split not in ['train', 'validation', 'test']:
        split = 'train'

    try:
        page = max(1, int(request.args.get('page', 1)))
        per_page = max(1, min(50, int(request.args.get('per_page', 10))))
    except ValueError:
        page, per_page = 1, 10

    doc_id, file_hash, doc_dir, file_size = _get_book_doc_id_and_dir(book)
    if not doc_dir:
        return jsonify({'examples': [], 'total': 0, 'page': page, 'per_page': per_page})

    jsonl_file = os.path.join(doc_dir, 'dataset', f'{split}.jsonl')
    if not os.path.exists(jsonl_file):
        return jsonify({'examples': [], 'total': 0, 'page': page, 'per_page': per_page})

    all_records = []
    try:
        with open(jsonl_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    all_records.append(json.loads(line))
    except Exception:
        pass

    total = len(all_records)
    total_pages = max(1, (total + per_page - 1) // per_page)
    start_idx = (page - 1) * per_page
    end_idx = start_idx + per_page
    slice_items = all_records[start_idx:end_idx]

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


@bp.route('/<int:book_id>/finetuning/rejected')
@login_required
def finetuning_rejected(book_id):
    book = Book.query.get_or_404(book_id)
    if book.user_id and book.user_id != current_user.id:
        return jsonify({'error': 'forbidden'}), 403

    try:
        page = max(1, int(request.args.get('page', 1)))
        per_page = max(1, min(50, int(request.args.get('per_page', 10))))
    except ValueError:
        page, per_page = 1, 10

    doc_id, file_hash, doc_dir, file_size = _get_book_doc_id_and_dir(book)
    if not doc_dir:
        return jsonify({'rejected': [], 'items': [], 'total': 0, 'total_count': 0, 'page': page, 'per_page': per_page})

    rejected_file = os.path.join(doc_dir, 'dataset', 'rejected.jsonl')
    if not os.path.exists(rejected_file):
        return jsonify({'rejected': [], 'items': [], 'total': 0, 'total_count': 0, 'page': page, 'per_page': per_page})

    all_records = []
    try:
        with open(rejected_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    all_records.append(json.loads(line))
    except Exception:
        pass

    total = len(all_records)
    total_pages = max(1, (total + per_page - 1) // per_page)
    start_idx = (page - 1) * per_page
    end_idx = start_idx + per_page
    slice_items = all_records[start_idx:end_idx]

    return jsonify({
        'rejected': slice_items,
        'items': slice_items,
        'total': total,
        'total_count': total,
        'page': page,
        'per_page': per_page,
        'total_pages': total_pages
    })


@bp.route('/<int:book_id>/finetuning/review', methods=['GET'])
@login_required
def finetuning_review(book_id):
    book = Book.query.get_or_404(book_id)
    if book.user_id and book.user_id != current_user.id:
        return jsonify({'error': 'forbidden'}), 403

    doc_id, file_hash, doc_dir, file_size = _get_book_doc_id_and_dir(book)
    if not doc_dir:
        return jsonify({'items': []})

    review_file = os.path.join(doc_dir, 'review', 'review.jsonl')
    if not os.path.exists(review_file):
        return jsonify({'items': []})

    items = []
    try:
        with open(review_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    it = json.loads(line)
                    # Normalize question and answer aliases
                    if 'question' not in it:
                        it['question'] = it.get('user_question', '')
                    if 'answer' not in it:
                        it['answer'] = it.get('assistant_answer', '')
                    if 'page_number' not in it and 'pages' in it:
                        it['page_number'] = it['pages'][0] if it['pages'] else 'N/A'
                    if 'decision' not in it:
                        it['decision'] = (it.get('status') or 'pending').lower().replace('_review', '')
                    items.append(it)
    except Exception:
        pass

    return jsonify({'items': items, 'count': len(items)})


@bp.route('/<int:book_id>/finetuning/review/<example_id>', methods=['POST'])
@login_required
def finetuning_review_action(book_id, example_id):
    book = Book.query.get_or_404(book_id)
    if book.user_id and book.user_id != current_user.id:
        return jsonify({'error': 'forbidden'}), 403

    data = request.get_json(silent=True) or {}
    action = data.get('action', '').upper()
    if action not in ['ACCEPT', 'REJECT', 'EDIT']:
        return jsonify({'error': 'Invalid review action. Must be ACCEPT, REJECT, or EDIT'}), 400

    doc_id, file_hash, doc_dir, file_size = _get_book_doc_id_and_dir(book)
    if not doc_dir:
        return jsonify({'error': 'Document not found'}), 404

    review_file = os.path.join(doc_dir, 'review', 'review.jsonl')
    if not os.path.exists(review_file):
        return jsonify({'error': 'Review queue not found'}), 404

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

    # Also sync review.csv
    csv_file = os.path.join(doc_dir, 'review', 'review.csv')
    try:
        import csv
        with open(csv_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["example_id", "category", "pages", "section", "user_question", "assistant_answer", "status"])
            for it in updated_items:
                pages_val = it.get('pages', [it.get('page_number')])
                pages_str = ",".join(str(p) for p in pages_val if p is not None)
                writer.writerow([
                    it.get('example_id', ''),
                    it.get('category', ''),
                    pages_str,
                    it.get('section', ''),
                    it.get('user_question') or it.get('question', ''),
                    it.get('assistant_answer') or it.get('answer', ''),
                    it.get('status', '')
                ])
    except Exception:
        pass

    return jsonify({'ok': True, 'status': 'updated', 'example_id': example_id, 'action': action})


@bp.route('/<int:book_id>/finetuning/download/<artifact_name>')
@login_required
def finetuning_download(book_id, artifact_name):
    book = Book.query.get_or_404(book_id)
    if book.user_id and book.user_id != current_user.id:
        return jsonify({'error': 'forbidden'}), 403

    allowed_files = {
        'train.jsonl': os.path.join('dataset', 'train.jsonl'),
        'validation.jsonl': os.path.join('dataset', 'validation.jsonl'),
        'test.jsonl': os.path.join('dataset', 'test.jsonl'),
        'rejected.jsonl': os.path.join('dataset', 'rejected.jsonl'),
        'dataset_manifest.json': 'dataset_manifest.json',
        'processing_report.json': 'processing_report.json',
        'canonical_document.json': 'canonical_document.json',
        'canonical_document.md': 'canonical_document.md',
        'canonical_records.json': 'canonical_records.json',
        'review.jsonl': os.path.join('review', 'review.jsonl'),
        'review.csv': os.path.join('review', 'review.csv'),
    }

    if artifact_name not in allowed_files:
        return jsonify({'error': 'Invalid artifact requested'}), 400

    doc_id, file_hash, doc_dir, file_size = _get_book_doc_id_and_dir(book)
    if not doc_dir:
        return jsonify({'error': 'Document not found'}), 404

    rel_path = allowed_files[artifact_name]
    target_path = os.path.abspath(os.path.join(doc_dir, rel_path))

    # Security check: ensure path stays within doc_dir
    if not target_path.startswith(doc_dir):
        return jsonify({'error': 'Access denied'}), 403

    if not os.path.exists(target_path):
        return jsonify({'error': f'Artifact {artifact_name} has not been generated yet'}), 404

    safe_title = re.sub(r'[^\w\-_\.]', '_', book.title)[:30]
    download_filename = f"{safe_title}_{artifact_name}"

    return send_file(
        target_path,
        as_attachment=True,
        download_name=download_filename
    )

