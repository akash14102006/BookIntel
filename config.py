import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-secret-key-1234'
    basedir = os.path.abspath(os.path.dirname(__file__))
    SQLALCHEMY_DATABASE_URI = os.environ.get('DATABASE_URL') or \
        'sqlite:///' + os.path.join(basedir, 'instance', 'app.db')
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    UPLOAD_FOLDER = os.path.join(basedir, 'uploads')
    # Single-document size limit in MB (configurable via MAX_SINGLE_DOCUMENT_SIZE_MB or MAX_FILE_SIZE_MB; default: 500 MB)
    MAX_FILE_SIZE_MB = int(
        os.environ.get('MAX_SINGLE_DOCUMENT_SIZE_MB') or
        os.environ.get('MAX_SINGLE_DOCUMENT_SIZE') or
        os.environ.get('MAX_FILE_SIZE_MB') or
        500
    )
    # Maximum HTTP request body size (defaults to MAX_FILE_SIZE_MB + 100 MB headroom for multipart MIME headers; default: 600 MB)
    # Note: If running behind Nginx, configure 'client_max_body_size 600M;' accordingly.
    MAX_CONTENT_LENGTH = int(
        os.environ.get('MAX_CONTENT_LENGTH') or
        ((MAX_FILE_SIZE_MB + 100) * 1024 * 1024)
    )
    GOOGLE_CLIENT_ID = os.environ.get('GOOGLE_CLIENT_ID')
    GOOGLE_CLIENT_SECRET = os.environ.get('GOOGLE_CLIENT_SECRET')
    FIREBASE_WEB_API_KEY = os.environ.get('FIREBASE_WEB_API_KEY') or 'AIzaSyB4SnVtJWw9XsI8FlBDm7SH8RAkocNHdb4'
    FIREBASE_PROJECT_ID = os.environ.get('FIREBASE_PROJECT_ID') or 'rag-view'

    # PaddleOCR + PP-StructureV3 Document Intelligence Configuration
    ENABLE_DOCUMENT_OCR = os.environ.get('ENABLE_DOCUMENT_OCR', 'true').lower() in ('true', '1', 't', 'yes')
    FORCE_OCR = os.environ.get('FORCE_OCR', 'false').lower() in ('true', '1', 't', 'yes')
    OCR_ENGINE = os.environ.get('OCR_ENGINE', 'paddleocr')
    STRUCTURE_ENGINE = os.environ.get('STRUCTURE_ENGINE', 'pp_structure_v3')
    OCR_CACHE_DIR = os.environ.get('OCR_CACHE_DIR') or os.path.join(basedir, 'instance', 'ocr_cache')
    OCR_LANGUAGE = os.environ.get('OCR_LANGUAGE', 'en')
    OCR_DEVICE = os.environ.get('OCR_DEVICE', 'cpu')

