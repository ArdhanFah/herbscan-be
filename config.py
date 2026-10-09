import os


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "herbalscan-secret-key-2024")
    UPLOAD_FOLDER = os.environ.get(
        "UPLOAD_FOLDER",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads"),
    )
    MAX_CONTENT_LENGTH = int(os.environ.get("MAX_CONTENT_LENGTH", 16 * 1024 * 1024))  # 16 MB
    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

    # CORS — comma-separated list, or "*" to allow all (Flutter Web / dev).
    CORS_ORIGINS = [
        origin.strip()
        for origin in os.environ.get("CORS_ORIGINS", "*").split(",")
        if origin.strip()
    ]

    # Absolute base URL used to build public image URLs.
    # Leave empty to derive from the incoming request (e.g. "https://api.example.com").
    PUBLIC_BASE_URL = os.environ.get("PUBLIC_BASE_URL", "")
