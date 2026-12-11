from datetime import datetime
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash

db = SQLAlchemy()


class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), default='user', nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    books = db.relationship('Book', backref='owner', lazy=True, cascade='all, delete-orphan')
    dataset_jobs = db.relationship('DatasetJob', backref='user', lazy=True, cascade='all, delete-orphan')


    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

class Book(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(200), nullable=False)
    author = db.Column(db.String(100))
    upload_date = db.Column(db.DateTime, default=datetime.utcnow)
    file_path = db.Column(db.String(500), nullable=False)
    extracted_text = db.Column(db.Text) # For raw text content
    processed = db.Column(db.Boolean, default=False)
    processing_status = db.Column(db.String(30), default='queued')
    processing_progress = db.Column(db.Integer, default=0)
    processing_error = db.Column(db.Text)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'))
    summaries = db.relationship('Summary', backref='book', lazy=True, cascade='all, delete-orphan')

class Summary(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    book_id = db.Column(db.Integer, db.ForeignKey('book.id'), nullable=False)
    summary_text = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    model_used = db.Column(db.String(50), nullable=False) # e.g. 'BART', 'GPT-3'
    parameters = db.Column(db.String(200)) # JSON string for params used (length, style)

class DatasetJob(db.Model):
    __tablename__ = 'dataset_job'
    id = db.Column(db.String(64), primary_key=True)
    name = db.Column(db.String(255), nullable=False, default='Untitled Dataset')
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    status = db.Column(db.String(32), nullable=False, default='QUEUED') # QUEUED, PROCESSING, COMPLETED, PARTIAL_SUCCESS, FAILED, CANCELLED
    status_reason = db.Column(db.Text, nullable=True)
    total_documents = db.Column(db.Integer, default=0)
    completed_documents = db.Column(db.Integer, default=0)
    failed_documents = db.Column(db.Integer, default=0)
    total_pages = db.Column(db.Integer, default=0)
    total_records = db.Column(db.Integer, default=0)
    raw_qa_count = db.Column(db.Integer, default=0)
    accepted_qa_count = db.Column(db.Integer, default=0)
    rejected_qa_count = db.Column(db.Integer, default=0)
    duplicate_qa_count = db.Column(db.Integer, default=0)
    train_count = db.Column(db.Integer, default=0)
    val_count = db.Column(db.Integer, default=0)
    test_count = db.Column(db.Integer, default=0)
    config_json = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    completed_at = db.Column(db.DateTime, nullable=True)
    documents = db.relationship('DocumentJob', backref='dataset', lazy=True, cascade='all, delete-orphan')

class DocumentJob(db.Model):
    __tablename__ = 'document_job'
    id = db.Column(db.String(64), primary_key=True)
    dataset_job_id = db.Column(db.String(64), db.ForeignKey('dataset_job.id'), nullable=False)
    filename = db.Column(db.String(255), nullable=False)
    file_path = db.Column(db.String(500), nullable=False)
    file_size = db.Column(db.Integer, default=0)
    file_hash = db.Column(db.String(64), default='')
    page_count = db.Column(db.Integer, default=0)
    status = db.Column(db.String(32), nullable=False, default='QUEUED') # QUEUED, PROCESSING, COMPLETED, COMPLETED_WITH_WARNING, FAILED, CANCELLED
    stage = db.Column(db.String(64), default='Queued')
    progress = db.Column(db.Integer, default=0)
    status_reason = db.Column(db.Text, nullable=True)
    error_message = db.Column(db.Text, nullable=True)
    canonical_records_count = db.Column(db.Integer, default=0)
    raw_qa_count = db.Column(db.Integer, default=0)
    accepted_qa_count = db.Column(db.Integer, default=0)
    rejected_qa_count = db.Column(db.Integer, default=0)
    duplicate_qa_count = db.Column(db.Integer, default=0)
    output_dir = db.Column(db.String(500), default='')
    diagnostics_json = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

