import os
from flask import Flask, jsonify, request
from flask_login import LoginManager
from sqlalchemy import text
from authlib.integrations.flask_client import OAuth
from werkzeug.exceptions import RequestEntityTooLarge, HTTPException
from config import Config
from app.models import db, User

login_manager = LoginManager()
login_manager.login_view = 'auth.login'
login_manager.login_message_category = 'warning'
oauth = OAuth()


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

@login_manager.unauthorized_handler
def unauthorized():
    wants_json = (
        request.is_json
        or request.path.startswith('/datasets')
        or 'application/json' in request.headers.get('Accept', '')
        or request.headers.get('X-Requested-With') == 'XMLHttpRequest'
    )
    if wants_json:
        return jsonify({
            'success': False,
            'ok': False,
            'error': {
                'code': 'UNAUTHORIZED',
                'message': 'Authentication required. Your session may have expired. Please sign in again.'
            }
        }), 401
    from flask import redirect, url_for, flash
    flash('Please sign in to access this page.', 'warning')
    return redirect(url_for('auth.login', next=request.path))

def create_app(config_class=Config):
    app = Flask(__name__)
    app.config.from_object(config_class)

    db.init_app(app)
    login_manager.init_app(app)
    oauth.init_app(app)

    if app.config.get('GOOGLE_CLIENT_ID') and app.config.get('GOOGLE_CLIENT_SECRET'):
        oauth.register(
            name='google',
            client_id=app.config['GOOGLE_CLIENT_ID'],
            client_secret=app.config['GOOGLE_CLIENT_SECRET'],
            server_metadata_url='https://accounts.google.com/.well-known/openid-configuration',
            client_kwargs={'scope': 'openid email profile'}
        )

    # Register blueprints safely
    from app.routes.main import bp as main_bp
    app.register_blueprint(main_bp)

    from app.routes.books import bp as books_bp
    app.register_blueprint(books_bp, url_prefix='/books')

    from app.routes.auth import bp as auth_bp
    app.register_blueprint(auth_bp, url_prefix='/auth')

    from app.routes.admin import bp as admin_bp
    app.register_blueprint(admin_bp, url_prefix='/admin')

    from app.routes.datasets import bp as datasets_bp
    app.register_blueprint(datasets_bp, url_prefix='/datasets')

    # Create tables if not exist (quick dev)
    with app.app_context():
        # Ensure directories exist based on Config to match database URI
        try:
            instance_path = os.path.join(config_class.basedir, 'instance')
            if not os.path.exists(instance_path):
                os.makedirs(instance_path)
            
            uploads_path = config_class.UPLOAD_FOLDER
            if not os.path.exists(uploads_path):
                os.makedirs(uploads_path)
        except OSError:
            pass
            
        db.create_all()

        # Lightweight compatibility patch for older SQLite databases.
        try:
            if str(app.config.get('SQLALCHEMY_DATABASE_URI', '')).startswith('sqlite'):
                cols = db.session.execute(text("PRAGMA table_info(book)")).fetchall()
                col_names = {row[1] for row in cols}
                if 'user_id' not in col_names:
                    db.session.execute(text("ALTER TABLE book ADD COLUMN user_id INTEGER"))
                    db.session.commit()
                if 'processing_status' not in col_names:
                    db.session.execute(text("ALTER TABLE book ADD COLUMN processing_status VARCHAR(30) DEFAULT 'queued'"))
                    db.session.commit()
                if 'processing_progress' not in col_names:
                    db.session.execute(text("ALTER TABLE book ADD COLUMN processing_progress INTEGER DEFAULT 0"))
                    db.session.commit()
                if 'processing_error' not in col_names:
                    db.session.execute(text("ALTER TABLE book ADD COLUMN processing_error TEXT"))
                    db.session.commit()

                user_cols = db.session.execute(text("PRAGMA table_info(user)")).fetchall()
                user_col_names = {row[1] for row in user_cols}
                if 'role' not in user_col_names:
                    db.session.execute(text("ALTER TABLE user ADD COLUMN role VARCHAR(20) DEFAULT 'user'"))
                    db.session.commit()
        except Exception:
            db.session.rollback()

    @app.errorhandler(413)
    @app.errorhandler(RequestEntityTooLarge)
    def handle_request_entity_too_large(error):
        max_bytes = app.config.get('MAX_CONTENT_LENGTH') or (600 * 1024 * 1024)
        max_mb = round(max_bytes / (1024 * 1024))
        doc_limit_mb = app.config.get('MAX_FILE_SIZE_MB', 500)
        wants_json = (
            request.is_json
            or request.path.startswith('/datasets')
            or request.path.startswith('/documents')
            or request.path.startswith('/upload')
            or 'application/json' in request.headers.get('Accept', '')
            or 'application/json' in (request.content_type or '')
            or request.headers.get('X-Requested-With') == 'XMLHttpRequest'
        )
        if wants_json:
            return jsonify({
                'success': False,
                'ok': False,
                'error': {
                    'code': 'REQUEST_ENTITY_TOO_LARGE',
                    'message': f'Upload payload exceeds the configured server limit ({max_mb} MB; single-document limit: {doc_limit_mb} MB). Please upload files independently.',
                    'limit_bytes': max_bytes,
                    'limit_mb': max_mb,
                    'single_document_limit_mb': doc_limit_mb
                }
            }), 413
        return f"<h1>413 Request Entity Too Large</h1><p>The total request size exceeds the configured limit ({max_mb} MB).</p>", 413

    @app.errorhandler(500)
    def handle_server_error(error):
        wants_json = (
            request.is_json
            or request.path.startswith('/datasets')
            or request.path.startswith('/documents')
            or 'application/json' in request.headers.get('Accept', '')
            or request.headers.get('X-Requested-With') == 'XMLHttpRequest'
        )
        if wants_json:
            return jsonify({
                'success': False,
                'ok': False,
                'error': {
                    'code': 'INTERNAL_SERVER_ERROR',
                    'message': 'An unexpected server error occurred during request execution.',
                    'details': str(error)
                }
            }), 500
        return "<h1>500 Internal Server Error</h1><p>An unexpected server error occurred.</p>", 500

    return app
