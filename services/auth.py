"""Autentikasi sederhana untuk endpoint admin.

Semua endpoint tulis (POST/PUT/DELETE) wajib menyertakan header
``X-Admin-Key`` yang nilainya sama dengan ``ADMIN_API_KEY`` pada config.
"""

import hmac
import logging

from fastapi import Header, HTTPException

from config import Config

logger = logging.getLogger("auth")


def is_admin_key(value: str) -> bool:
    expected = Config.ADMIN_API_KEY or ""
    return bool(expected and value and hmac.compare_digest(value, expected))


def require_admin(x_admin_key: str = Header(default="")) -> None:
    expected = Config.ADMIN_API_KEY or ""
    if not expected:
        raise HTTPException(status_code=503, detail="ADMIN_API_KEY belum dikonfigurasi.")
    if not is_admin_key(x_admin_key):
        raise HTTPException(status_code=401, detail="Admin key tidak valid.")
