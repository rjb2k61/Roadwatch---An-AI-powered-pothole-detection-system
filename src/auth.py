"""
Authentication & Session Security Module for RoadWatch (`src/auth.py`).

Provides:
- Secure password hashing & verification using PBKDF2-HMAC-SHA256 with random 16-byte salts.
- Email & password validation.
- Cryptographically random session token generation and SHA-256 token hashing for DB storage.
- FastAPI dependencies (`get_current_user`, `get_optional_user`) supporting both
  `Authorization: Bearer <token>` headers and `roadwatch_session` cookies.
"""

import hashlib
import hmac
import re
import secrets
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from fastapi import Cookie, Header, HTTPException, status

from src.database import (
    DEFAULT_DB_PATH,
    create_session,
    delete_session_by_token_hash,
    get_user_by_session_hash,
)

PBKDF2_ITERATIONS = 200_000
SESSION_TTL_DAYS = 7
SESSION_COOKIE_NAME = "roadwatch_session"

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


def normalize_email(email: str) -> str:
    return (email or "").strip().lower()


def validate_registration_input(
    name: str, email: str, password: str
) -> Tuple[bool, str]:
    clean_name = (name or "").strip()
    clean_email = normalize_email(email)
    if len(clean_name) < 2:
        return False, "Name must be at least 2 characters long."
    if len(clean_name) > 80:
        return False, "Name must be 80 characters or fewer."
    if not _EMAIL_RE.match(clean_email):
        return False, "Please enter a valid email address."
    if not password or len(password) < 8:
        return False, "Password must be at least 8 characters long."
    if len(password) > 128:
        return False, "Password must be 128 characters or fewer."
    return True, ""


def hash_password(password: str) -> str:
    """Hash a plaintext password using PBKDF2-HMAC-SHA256 with a random salt."""
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS
    )
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2-HMAC-SHA256 hash."""
    try:
        scheme, iter_str, salt_hex, hash_hex = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
        computed = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt, iterations
        )
        return hmac.compare_digest(computed, expected)
    except Exception:
        return False


def hash_session_token(raw_token: str) -> str:
    """Hash an opaque session token with SHA-256 before storing or looking up in SQLite."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def issue_user_session(
    user_id: int, db_path: Path = DEFAULT_DB_PATH
) -> str:
    """Generate a new random session token, persist its hash, and return the raw token."""
    raw_token = secrets.token_urlsafe(32)
    token_hash = hash_session_token(raw_token)
    create_session(
        user_id=user_id,
        token_hash=token_hash,
        ttl_days=SESSION_TTL_DAYS,
        db_path=db_path,
    )
    return raw_token


def revoke_user_session(
    raw_token: Optional[str], db_path: Path = DEFAULT_DB_PATH
) -> None:
    if not raw_token:
        return
    delete_session_by_token_hash(hash_session_token(raw_token), db_path=db_path)


def extract_token_from_request(
    authorization: Optional[str],
    cookie_token: Optional[str],
) -> Optional[str]:
    if authorization:
        parts = authorization.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip()
    if cookie_token and cookie_token.strip():
        return cookie_token.strip()
    return None


def resolve_user_from_token(
    raw_token: Optional[str], db_path: Path = DEFAULT_DB_PATH
) -> Optional[Dict[str, Any]]:
    if not raw_token:
        return None
    return get_user_by_session_hash(hash_session_token(raw_token), db_path=db_path)


async def get_optional_user(
    authorization: Optional[str] = Header(default=None),
    roadwatch_session: Optional[str] = Cookie(default=None),
) -> Optional[Dict[str, Any]]:
    """FastAPI dependency returning the authenticated user dict or None."""
    token = extract_token_from_request(authorization, roadwatch_session)
    return resolve_user_from_token(token)


async def get_current_user(
    authorization: Optional[str] = Header(default=None),
    roadwatch_session: Optional[str] = Cookie(default=None),
) -> Dict[str, Any]:
    """FastAPI dependency enforcing authentication; raises 401 if unauthenticated."""
    token = extract_token_from_request(authorization, roadwatch_session)
    user = resolve_user_from_token(token)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please sign in to continue.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user
