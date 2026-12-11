import secrets
import json
from urllib import request as urllib_request
from urllib.error import HTTPError, URLError
from flask import Blueprint, render_template, redirect, url_for, flash, current_app, request, jsonify
from flask_login import login_user, logout_user, current_user, login_required
from app.forms import RegisterForm, LoginForm
from app.models import db, User
from app import oauth

bp = Blueprint('auth', __name__)


def _build_unique_username(base_name):
    base = (base_name or 'firebase_user').strip().replace(' ', '_')
    base = ''.join(ch for ch in base if ch.isalnum() or ch == '_') or 'firebase_user'
    candidate = base
    index = 1
    while User.query.filter_by(username=candidate).first():
        candidate = f"{base}_{index}"
        index += 1
    return candidate


@bp.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('books.dashboard'))

    form = RegisterForm()
    if form.validate_on_submit():
        existing_user = User.query.filter(
            (User.email == form.email.data) | (User.username == form.username.data)
        ).first()
        if existing_user:
            flash('Username or email already exists.', 'warning')
            return render_template('register.html', form=form)

        user = User(username=form.username.data, email=form.email.data)
        user.set_password(form.password.data)
        if User.query.count() == 0:
            user.role = 'admin'
        db.session.add(user)
        db.session.commit()
        flash('Account created successfully. Please sign in.', 'success')
        return redirect(url_for('auth.login'))

    google_enabled = bool(current_app.config.get('GOOGLE_CLIENT_ID') and current_app.config.get('GOOGLE_CLIENT_SECRET'))
    return render_template('register.html', form=form, google_enabled=google_enabled)


@bp.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('books.dashboard'))

    # Optional mode flag so UI can distinguish user vs admin login entrypoint.
    mode = (request.args.get('mode') or 'user').strip().lower()
    if mode not in ['user', 'admin']:
        mode = 'user'

    form = LoginForm()
    if form.validate_on_submit():
        user = User.query.filter_by(email=form.email.data).first()
        if user and user.check_password(form.password.data):
            login_user(user)
            flash('Welcome back.', 'success')
            return redirect(url_for('books.dashboard'))

        flash('Invalid email or password.', 'danger')

    google_enabled = bool(current_app.config.get('GOOGLE_CLIENT_ID') and current_app.config.get('GOOGLE_CLIENT_SECRET'))
    return render_template('login.html', form=form, google_enabled=google_enabled, mode=mode)


@bp.route('/google')
def google_login():
    if current_user.is_authenticated:
        return redirect(url_for('books.dashboard'))

    google_enabled = bool(current_app.config.get('GOOGLE_CLIENT_ID') and current_app.config.get('GOOGLE_CLIENT_SECRET'))
    if not google_enabled:
        flash('Google sign-in is not configured yet. Add GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET.', 'warning')
        return redirect(url_for('auth.login'))

    redirect_uri = url_for('auth.google_callback', _external=True)
    return oauth.google.authorize_redirect(redirect_uri)


@bp.route('/google/callback')
def google_callback():
    try:
        token = oauth.google.authorize_access_token()
        user_info = token.get('userinfo')
        if not user_info:
            user_info = oauth.google.userinfo()
    except Exception:
        flash('Google sign-in failed. Please try again.', 'danger')
        return redirect(url_for('auth.login'))

    email = user_info.get('email')
    if not email:
        flash('Google account did not provide an email.', 'danger')
        return redirect(url_for('auth.login'))

    user = User.query.filter_by(email=email).first()
    if not user:
        base_username = (user_info.get('name') or email.split('@')[0] or 'google_user').strip().replace(' ', '_')
        username = base_username
        index = 1
        while User.query.filter_by(username=username).first():
            username = f"{base_username}_{index}"
            index += 1

        user = User(username=username, email=email)
        user.set_password(secrets.token_urlsafe(24))
        db.session.add(user)
        db.session.commit()

    login_user(user)
    next_url = request.args.get('next')
    flash('Signed in with Google successfully.', 'success')
    return redirect(next_url or url_for('books.dashboard'))


@bp.route('/firebase-login', methods=['POST'])
def firebase_login():
    if current_user.is_authenticated:
        return jsonify({'ok': True, 'redirect': url_for('books.dashboard')})

    data = request.get_json(silent=True) or {}
    id_token = data.get('idToken')
    if not id_token:
        return jsonify({'ok': False, 'error': 'Missing Firebase token.'}), 400

    api_key = current_app.config.get('FIREBASE_WEB_API_KEY')
    if not api_key:
        return jsonify({'ok': False, 'error': 'Firebase API key is not configured on server.'}), 500

    verify_url = f"https://identitytoolkit.googleapis.com/v1/accounts:lookup?key={api_key}"
    payload = json.dumps({'idToken': id_token}).encode('utf-8')
    req = urllib_request.Request(
        verify_url,
        data=payload,
        headers={'Content-Type': 'application/json'},
        method='POST'
    )

    try:
        with urllib_request.urlopen(req, timeout=10) as resp:
            verified = json.loads(resp.read().decode('utf-8'))
    except (HTTPError, URLError, TimeoutError):
        return jsonify({'ok': False, 'error': 'Failed to verify Firebase token.'}), 401

    users = verified.get('users') or []
    if not users:
        return jsonify({'ok': False, 'error': 'Invalid Firebase token.'}), 401

    profile = users[0]
    email = profile.get('email')
    firebase_uid = profile.get('localId') or profile.get('rawId')

    # Some providers/accounts can return no email; fall back to a stable UID-based pseudo email.
    if not email and firebase_uid:
        email = f"firebase_{firebase_uid}@firebase.local"

    if not email:
        return jsonify({'ok': False, 'error': 'Firebase account is missing both email and UID.'}), 400

    display_name = profile.get('displayName') or (firebase_uid and f"user_{firebase_uid[:8]}") or email.split('@')[0]
    user = User.query.filter_by(email=email).first()

    if not user:
        username = _build_unique_username(display_name)
        user = User(username=username, email=email)
        user.set_password(secrets.token_urlsafe(24))
        db.session.add(user)
        db.session.commit()

    login_user(user)
    return jsonify({'ok': True, 'redirect': url_for('books.dashboard')})


@bp.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out.', 'success')
    return redirect(url_for('main.index'))
