from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import HTTPException, UploadFile

from .config import settings

logger = logging.getLogger("roadlabel.upload")

ALLOWED_UPLOAD_MIMES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
ALLOWED_UPLOAD_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def has_valid_image_magic(head: bytes) -> bool:
    """Validate JPEG, PNG, or WEBP file signatures from initial bytes."""
    if len(head) < 12:
        return False
    if head.startswith(b"\xff\xd8\xff"):
        return True
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return True
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return True
    return False


async def read_and_validate_upload(file: UploadFile) -> bytes:
    """
    Validates uploaded image MIME type, extension, streaming size limit, and magic bytes.
    Writes to a confined temporary file in settings.temp_dir and guarantees cleanup.
    """
    content_type = (file.content_type or "").lower()
    ext = Path(os.path.basename(file.filename or "upload.jpg")).suffix.lower()
    if content_type and content_type not in ALLOWED_UPLOAD_MIMES and ext not in ALLOWED_UPLOAD_EXTS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format. Please upload a JPG, PNG, or WEBP image.",
        )

    tmp_path: Optional[Path] = None
    try:
        settings.temp_dir.mkdir(parents=True, exist_ok=True)
        total_read = 0
        chunks: list[bytes] = []

        with tempfile.NamedTemporaryFile(
            dir=str(settings.temp_dir),
            prefix="upload_",
            suffix=ext if ext in ALLOWED_UPLOAD_EXTS else ".img",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            while True:
                chunk = await file.read(1024 * 256)
                if not chunk:
                    break
                total_read += len(chunk)
                if total_read > settings.max_image_bytes:
                    max_mb = settings.max_image_bytes // (1024 * 1024)
                    raise HTTPException(
                        status_code=413,
                        detail=f"Uploaded image exceeds max allowed size ({max_mb} MB).",
                    )
                tmp_file.write(chunk)
                chunks.append(chunk)

        if total_read == 0:
            raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

        raw_bytes = b"".join(chunks)
        if not has_valid_image_magic(raw_bytes[:16]):
            raise HTTPException(
                status_code=400,
                detail="Uploaded file failed image signature validation (expected valid JPEG, PNG, or WEBP).",
            )
        return raw_bytes
    finally:
        await file.close()
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                logger.warning("Could not delete temporary upload file: %s", tmp_path)
