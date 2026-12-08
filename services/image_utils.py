"""Helper validasi file gambar yang dipakai endpoint upload."""

import io
from typing import Optional

from PIL import Image, UnidentifiedImageError

from config import Config


def allowed_file(filename: str) -> bool:
    """Check if the uploaded file has an allowed extension."""
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in Config.ALLOWED_EXTENSIONS
    )


def detect_image_type(data: bytes) -> Optional[str]:
    """Detect actual image format from file magic bytes (JPG, PNG, or WebP)."""
    if len(data) < 12:
        return None
    if data[:3] == b"\xff\xd8\xff":
        return "jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


def validate_image_bytes(data: bytes) -> Optional[str]:
    """
    Validate file content using magic bytes and Pillow decoding.
    Returns an Indonesian error message if invalid/corrupt, or None if valid.
    """
    if detect_image_type(data) is None:
        return "Isi file tidak valid. Pastikan file benar-benar gambar JPG, PNG, atau WebP."

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            img.convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        return "File gambar rusak atau korup dan tidak dapat diproses."

    return None
