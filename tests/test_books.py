import os
import io
import time
import json
import pytest
from app.models import db, User, Book, Summary
from app.utils import extract_text, _clean_extracted_text, generate_summaries, process_book, build_quiz_questions

def test_text_cleaning():
    raw_text = """
    Confidential - Intended Solely for Educational Institutions.
    This is line one of important content.
    This is line one of important content.
    This is line two of important content with key concepts.
    Disclaimer: received this document through email in error.
    """
    cleaned = _clean_extracted_text(raw_text)
    assert "Confidential" not in cleaned
    assert "Disclaimer" not in cleaned
    assert "line one of important content" in cleaned
    assert "line two of important content" in cleaned

def test_quiz_generation():
    text = "Artificial intelligence and machine learning are revolutionizing software development. Natural language processing enables computers to understand human language and summarize long documents automatically. Data science combines domain expertise, programming skills, and knowledge of mathematics and statistics to extract meaningful insights from data."
    questions = build_quiz_questions(text, num_questions=3)
    assert len(questions) > 0
    for q in questions:
        assert 'prompt' in q
        assert 'options' in q
        assert len(q['options']) == 4
        assert 'correct_index' in q

def test_book_upload_and_processing(client, app, tmp_path):
    # Register user
    client.post('/auth/register', data={
        'username': 'bookuser',
        'email': 'bookuser@example.com',
        'password': 'password123',
        'confirm_password': 'password123'
    })
    # Login
    client.post('/auth/login', data={
        'email': 'bookuser@example.com',
        'password': 'password123'
    })

    # Upload text via paste abstract
    sample_text = "Python is a high-level programming language created by Guido van Rossum. It emphasizes code readability and software design flexibility. Artificial intelligence, web development, and data analysis heavily rely on Python packages like Flask, NumPy, and PyTorch."
    response = client.post('/books/upload', data={
        'title': 'Test Python Guide',
        'author': 'Guido',
        'abstract_text': sample_text,
        'summary_types': ['short', 'detailed', 'bullets']
    }, follow_redirects=True)
    assert response.status_code == 200

    with app.app_context():
        # Wait for the background worker started by /books/upload to complete
        for _ in range(30):
            db.session.expire_all()
            book = Book.query.filter_by(title='Test Python Guide').first()
            if book and book.processing_status in ['completed', 'failed']:
                break
            time.sleep(0.5)

        book = Book.query.filter_by(title='Test Python Guide').first()
        print("BOOK STATUS:", book.processing_status if book else None)
        print("BOOK ERROR:", book.processing_error if book else None)
        assert book is not None
        assert book.author == 'Guido'
        assert book.processed is True
        assert book.processing_status == 'completed'
        assert len(book.summaries) >= 3

    # View book page
    response = client.get(f'/books/{book.id}')
    assert response.status_code == 200
    assert b'Test Python Guide' in response.data

    # Download summary TXT
    response = client.get(f'/books/{book.id}/download?format=txt')
    assert response.status_code == 200
    assert b'Summary Report' in response.data or b'Title: Test Python Guide' in response.data

    # Download summary PDF
    response = client.get(f'/books/{book.id}/download?format=pdf')
    assert response.status_code == 200
    assert response.mimetype == 'application/pdf'

    # Download summary DOCX
    response = client.get(f'/books/{book.id}/download?format=docx')
    assert response.status_code == 200
    assert 'wordprocessingml' in response.mimetype

    # Status check API
    response = client.get(f'/books/{book.id}/status')
    assert response.status_code == 200
    data = response.get_json()
    assert data['status'] == 'completed'
    assert data['progress'] == 100

    # Delete book
    response = client.post(f'/books/{book.id}/delete', follow_redirects=True)
    assert response.status_code == 200
    with app.app_context():
        assert Book.query.get(book.id) is None
        assert Summary.query.filter_by(book_id=book.id).count() == 0
