from flask import Blueprint, render_template, redirect, url_for
from flask_login import current_user, login_required
from app.routes.datasets import _handle_single_file_upload

bp = Blueprint('main', __name__)

@bp.route('/')
def index():
    if current_user.is_authenticated:
        return redirect(url_for('books.dashboard'))
    return render_template('index.html', title='Home')


@bp.route('/documents/upload', methods=['POST'])
@login_required
def root_documents_upload():
    """Top-level /documents/upload route for single file uploads."""
    return _handle_single_file_upload()
