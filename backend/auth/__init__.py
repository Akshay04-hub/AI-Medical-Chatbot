"""
auth/__init__.py — Authentication Package
==========================================
This package will house all authentication logic in Module 2:

    auth/
    ├── __init__.py          ← This file
    ├── auth_service.py      ← Register / login / logout business logic
    ├── jwt_handler.py       ← JWT token creation, validation, refresh
    ├── password_handler.py  ← bcrypt hashing & verification
    └── decorators.py        ← @require_auth, @require_role Flask decorators

Planned route prefix: /api/v1/auth
"""
