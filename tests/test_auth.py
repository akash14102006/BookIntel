import pytest
from app.models import User

def test_register(client, app):
    response = client.post('/auth/register', data={
        'username': 'testuser',
        'email': 'test@example.com',
        'password': 'password',
        'confirm_password': 'password'
    }, follow_redirects=True)
    assert response.status_code == 200
    with app.app_context():
        assert User.query.count() == 1
        assert User.query.first().email == 'test@example.com'

def test_login_logout(client, app):
    # Register first
    client.post('/auth/register', data={
        'username': 'testuser',
        'email': 'test@example.com',
        'password': 'password',
        'confirm_password': 'password'
    }, follow_redirects=True)

    # Login
    response = client.post('/auth/login', data={
        'email': 'test@example.com',
        'password': 'password'
    }, follow_redirects=True)
    assert b'My Books' in response.data

    # Logout
    response = client.get('/auth/logout', follow_redirects=True)
    assert b'Read Less. Understand More.' in response.data
