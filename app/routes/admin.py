from functools import wraps

from flask import Blueprint, render_template, redirect, url_for, flash, request, jsonify
from flask_login import login_required, current_user

from app.models import db, User, Book, Summary

bp = Blueprint('admin', __name__)


def _build_dashboard_payload():
    users = User.query.order_by(User.created_at.desc()).all()
    books = Book.query.order_by(Book.upload_date.desc()).all()

    payload = {
        'stats': {
            'users': len(users),
            'books': len(books),
            'summaries': Summary.query.count(),
        },
        'users': [
            {
                'id': user.id,
                'username': user.username,
                'email': user.email,
                'role': user.role,
                'uploaded_books': len(user.books),
            }
            for user in users
        ],
        'books': [
            {
                'id': book.id,
                'title': book.title,
                'author': book.author or 'n/a',
                'owner': book.owner.username if book.owner else 'n/a',
                'date': book.upload_date.strftime('%d %b %Y'),
            }
            for book in books
        ],
    }
    return payload


def admin_required(view_func):
    @wraps(view_func)
    def wrapper(*args, **kwargs):
        if not current_user.is_authenticated or current_user.role != 'admin':
            flash('Admin access required.', 'danger')
            return redirect(url_for('main.index'))
        return view_func(*args, **kwargs)

    return wrapper


@bp.route('/dashboard')
@login_required
@admin_required
def dashboard():
    dashboard_data = _build_dashboard_payload()
    return render_template(
        'admin_dashboard.html',
        users=dashboard_data['users'],
        books=dashboard_data['books'],
        stats=dashboard_data['stats'],
    )


@bp.route('/dashboard-data')
@login_required
@admin_required
def dashboard_data():
    return jsonify(_build_dashboard_payload())


@bp.route('/set-role/<int:user_id>', methods=['POST'])
@login_required
@admin_required
def set_role(user_id):
    user = User.query.get_or_404(user_id)
    role = (request.form.get('role') or 'user').strip().lower()
    if role not in ['admin', 'user']:
        flash('Invalid role.', 'warning')
        return redirect(url_for('admin.dashboard'))

    if user.id == current_user.id and role != 'admin':
        flash('You cannot remove your own admin role.', 'warning')
        return redirect(url_for('admin.dashboard'))

    user.role = role
    db.session.commit()
    flash(f'Updated role for {user.username} to {role}.', 'success')
    return redirect(url_for('admin.dashboard'))


@bp.route('/delete-user/<int:user_id>', methods=['POST'])
@login_required
@admin_required
def delete_user(user_id):
    user = User.query.get_or_404(user_id)

    if user.id == current_user.id:
        flash('You cannot delete your own account from the admin dashboard.', 'warning')
        return redirect(url_for('admin.dashboard'))

    if user.role == 'admin' and User.query.filter_by(role='admin').count() <= 1:
        flash('Cannot delete the last admin account.', 'warning')
        return redirect(url_for('admin.dashboard'))

    user_books = Book.query.filter_by(user_id=user.id).all()
    for book in user_books:
        Summary.query.filter_by(book_id=book.id).delete()
        db.session.delete(book)

    db.session.delete(user)
    db.session.commit()
    flash(f'Deleted user {user.username} and related books.', 'success')
    return redirect(url_for('admin.dashboard'))


@bp.route('/delete-book/<int:book_id>', methods=['POST'])
@login_required
@admin_required
def delete_book(book_id):
    book = Book.query.get_or_404(book_id)
    Summary.query.filter_by(book_id=book.id).delete()
    db.session.delete(book)
    db.session.commit()
    flash(f'Deleted book "{book.title}".', 'success')
    return redirect(url_for('admin.dashboard'))
