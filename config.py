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
