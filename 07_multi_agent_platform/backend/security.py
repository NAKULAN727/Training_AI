"""Authentication, password hashing, input/file validation, and rate limiting."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Deque, Dict, Optional, Tuple

from starlette.requests import Request

from backend.database import Database

ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".webm", ".ogg", ".m4a", ".flac"}
ALLOWED_DATA_EXTENSIONS = {".csv", ".tsv", ".json"}


def hash_password(password: str) -> str:
    """Hash a password with a random 16-byte salt using PBKDF2-HMAC-SHA256."""
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000).hex()
    return f"{salt}${digest}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored PBKDF2 salt$digest string."""
    try:
        salt, expected_digest = stored_hash.split("$", 1)
    except ValueError:
        return False
    computed = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000).hex()
    return hmac.compare_digest(computed, expected_digest)


def generate_session_token() -> Tuple[str, str]:
    """Return (bearer_token, iso_expiry_7_days)."""
    token = f"map_{secrets.token_urlsafe(32)}"
    expires = (datetime.now(timezone.utc) + timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return token, expires


def extract_bearer_token(request: Request) -> Optional[str]:
    """Extract Bearer token from Authorization header or query param (for WS/SSE)."""
    auth = request.headers.get("Authorization", "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    query_token = request.query_params.get("token", "").strip()
    return query_token or None


def authenticate_request(request: Request, db: Database) -> Optional[Dict]:
    """Validate Bearer token against SQLite user_sessions and expiry."""
    token = extract_bearer_token(request)
    if not token:
        return None
    user = db.get_session_user(token)
    if not user:
        return None
    if user["expires_at"] < datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"):
        db.delete_session(token)
        return None
    return user


def validate_upload_file(filename: str, size_bytes: int, max_upload_mb: int) -> str:
    """Validate uploaded filename extension and size; return file category."""
    ext = Path(filename or "").suffix.lower()
    max_bytes = max_upload_mb * 1024 * 1024
    if size_bytes <= 0:
        raise ValueError("Uploaded file is empty.")
    if size_bytes > max_bytes:
        raise ValueError(f"File exceeds maximum allowed size of {max_upload_mb} MB.")

    if ext in ALLOWED_IMAGE_EXTENSIONS:
        return "image"
    if ext in ALLOWED_AUDIO_EXTENSIONS:
        return "audio"
    if ext in ALLOWED_DATA_EXTENSIONS:
        return "data"
    raise ValueError(
        f"Unsupported file type '{ext}'. Allowed: images ({', '.join(sorted(ALLOWED_IMAGE_EXTENSIONS))}), "
        f"audio ({', '.join(sorted(ALLOWED_AUDIO_EXTENSIONS))}), data ({', '.join(sorted(ALLOWED_DATA_EXTENSIONS))})."
    )


class SlidingWindowRateLimiter:
    """In-memory per-key sliding-window rate limiter (requests per 60 seconds)."""

    def __init__(self, limit_per_minute: int = 60) -> None:
        self.limit = limit_per_minute
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)

    def check(self, key: str) -> Tuple[bool, int]:
        """Record a hit and return (allowed, remaining_quota)."""
        now = time.monotonic()
        bucket = self._hits[key]
        cutoff = now - 60.0
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= self.limit:
            return False, 0
        bucket.append(now)
        return True, max(0, self.limit - len(bucket))
