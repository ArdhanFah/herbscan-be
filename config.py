import os


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "herbalscan-secret-key-2024")
    UPLOAD_FOLDER = os.environ.get(
        "UPLOAD_FOLDER",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads"),
    )
    PLANT_IMAGES_FOLDER = os.environ.get(
        "PLANT_IMAGES_FOLDER",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "plants"),
    )
    MAX_CONTENT_LENGTH = int(os.environ.get("MAX_CONTENT_LENGTH", 16 * 1024 * 1024))  # 16 MB
    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

    # Application environment: "development" (default) or "production"
    APP_ENV = os.environ.get("APP_ENV", "development").strip().lower()

    # CORS — comma-separated list of allowed origins.
    # In production (APP_ENV=production), set CORS_ORIGINS explicitly; do not use "*".
    _default_cors = "" if APP_ENV == "production" else "*"
    CORS_ORIGINS = [
        origin.strip()
        for origin in os.environ.get("CORS_ORIGINS", _default_cors).split(",")
        if origin.strip()
    ]

    # Rate limit for POST /api/classify (slowapi format, e.g. "10/minute")
    RATE_LIMIT_CLASSIFY = os.environ.get("RATE_LIMIT_CLASSIFY", "10/minute")

    # Admin API key for write endpoints (header: X-Admin-Key).
    # Wajib diganti di production lewat environment variable.
    ADMIN_API_KEY = os.environ.get("ADMIN_API_KEY", "herbalscan-admin-dev")

    # Absolute base URL used to build public image URLs.
    # Leave empty to derive from the incoming request (e.g. "https://api.example.com").
    PUBLIC_BASE_URL = os.environ.get("PUBLIC_BASE_URL", "")

    # Toggle background removal (rembg) before inference.
    # Set USE_BACKGROUND_REMOVAL=false to feed the raw image to the model.
    USE_BACKGROUND_REMOVAL = os.environ.get("USE_BACKGROUND_REMOVAL", "true").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )

    # ── Leaf gate (model B): decides "is this a leaf at all?" before model A runs ──
    # Runs on the RAW image (not the rembg cutout) because backgrounds carry the signal
    # for charts, screenshots and UI. Missing model file => gate is skipped gracefully.
    GATE_ENABLED = os.environ.get("GATE_ENABLED", "true").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    GATE_MODEL_PATH = os.environ.get(
        "GATE_MODEL_PATH",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "gate", "gate_leaf.pt"),
    )
    GATE_CONFIG_PATH = os.environ.get(
        "GATE_CONFIG_PATH",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "gate", "gate_config.json"),
    )
    # Probability of "leaf" below this value rejects the image as "bukan_daun".
    GATE_THRESHOLD = float(os.environ.get("GATE_THRESHOLD", "0.5"))

    # ── Out-of-distribution guard on model A's RAW (uncalibrated) logits ──
    OOD_CHECK_ENABLED = os.environ.get("OOD_CHECK_ENABLED", "true").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    OOD_ENTROPY_THRESHOLD = float(os.environ.get("OOD_ENTROPY_THRESHOLD", "1.5"))
    OOD_ENERGY_THRESHOLD = float(os.environ.get("OOD_ENERGY_THRESHOLD", "-3.0"))
