import pytest
from app.models import db, User, Book

def test_admin_dashboard_and_permissions(client, app):
    # First user registered automatically becomes admin
    client.post('/auth/register', data={
        'username': 'adminuser',
        'email': 'admin@example.com',
        'password': 'password123',
        'confirm_password': 'password123'
    })
    
    # Login admin
    client.post('/auth/login', data={
        'email': 'admin@example.com',
        'password': 'password123'
    })

    # Access admin dashboard
    response = client.get('/admin/dashboard')
    assert response.status_code == 200
    assert b'Admin Control Panel' in response.data or b'adminuser' in response.data

    # Register regular user
    client.get('/auth/logout')
    client.post('/auth/register', data={
        'username': 'normaluser',
        'email': 'normal@example.com',
        'password': 'password123',
        'confirm_password': 'password123'
    })
    client.post('/auth/login', data={
        'email': 'normal@example.com',
        'password': 'password123'
    })

    # Regular user attempting admin dashboard should be redirected
    response = client.get('/admin/dashboard', follow_redirects=True)
    assert b'Admin access required' in response.data
