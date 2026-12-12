"""Secure file upload validation, checksum calculation, and metadata persistence."""

from __future__ import annotations

import hashlib
import mimetypes
import re
import uuid
from pathlib import Path
from typing import Any, Dict

from PIL import Image

from backend.config import UPLOADS_DIR, PlatformSettings
from backend.database import Database
from backend.security import validate_upload_file


class FileService:
    """Handles secure validation, storage, and DB registration of uploaded files."""

    def __init__(self, settings: PlatformSettings, db: Database) -> None:
        self.settings = settings
        self.db = db
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _safe_filename(name: str) -> str:
        base = Path(name or "upload.bin").name
        return re.sub(r"[^a-zA-Z0-9._-]+", "_", base)[:100]

    def store_bytes(
        self,
        user_id: str,
        filename: str,
        raw_bytes: bytes,
        content_type: str = "",
    ) -> Dict[str, Any]:
        """Validate, inspect, store on disk, and record metadata in SQLite."""
        category = validate_upload_file(filename, len(raw_bytes), self.settings.max_upload_mb)
        safe_name = self._safe_filename(filename)
        file_id = f"file_{uuid.uuid4().hex[:12]}"
        user_dir = UPLOADS_DIR / user_id
        user_dir.mkdir(parents=True, exist_ok=True)

        stored_name = f"{file_id}_{safe_name}"
        dest = user_dir / stored_name
        dest.write_bytes(raw_bytes)

        guessed_mime = content_type or mimetypes.guess_type(safe_name)[0] or "application/octet-stream"
        sha256 = hashlib.sha256(raw_bytes).hexdigest()

        meta: Dict[str, Any] = {}
        if category == "image":
            try:
                with Image.open(dest) as img:
                    img.verify()
                with Image.open(dest) as img2:
                    meta["width"], meta["height"] = img2.size
                    meta["format"] = img2.format
            except Exception as exc:  # noqa: BLE001
                dest.unlink(missing_ok=True)
                raise ValueError(f"Invalid or corrupted image file '{safe_name}': {exc}") from exc

        record = {
            "id": file_id,
            "user_id": user_id,
            "original_name": Path(filename or safe_name).name,
            "stored_name": stored_name,
            "file_path": str(dest),
            "mime_type": guessed_mime,
            "file_category": category,
            "size_bytes": len(raw_bytes),
            "sha256": sha256,
            "metadata": meta,
        }
        return self.db.save_uploaded_file(record)
