import os
import shutil
import uuid
from typing import Optional

from fastapi import FastAPI, File, Form, Header, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from config import Config
from services.ml_service import predict_leaf
from services.firestore_service import (
    save_scan_history,
    get_all_plants,
    get_plant_by_id,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = Config.UPLOAD_FOLDER
MAX_CONTENT_LENGTH = Config.MAX_CONTENT_LENGTH
ALLOWED_EXTENSIONS = Config.ALLOWED_EXTENSIONS

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = FastAPI(title="HerbalScan API", version="2.0.0")

# ──────────────────────────────────────
# CORS (Flutter Web / dev clients)
# ──────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=Config.CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def allowed_file(filename: str) -> bool:
    """Check if the uploaded file has an allowed extension."""
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def build_image_url(request: Request, filename: str) -> str:
    """Absolute URL for an uploaded file (respects PUBLIC_BASE_URL if set)."""
    if Config.PUBLIC_BASE_URL:
        return f"{Config.PUBLIC_BASE_URL.rstrip('/')}/uploads/{filename}"
    return str(request.url_for("uploaded_file", filename=filename))


# ──────────────────────────────────────
# API Info & Health
# ──────────────────────────────────────

@app.get("/")
def root():
    """API index — points clients to the available endpoints."""
    return {
        "name": "HerbalScan API",
        "version": "2.0.0",
        "docs": "/docs",
        "endpoints": {
            "health": "GET /health",
            "plants": "GET /api/plants",
            "plant_detail": "GET /api/plants/{class_id}",
            "classify": "POST /api/classify",
            "uploaded_file": "GET /uploads/{filename}",
        },
    }


@app.get("/health")
def health():
    """Liveness probe for container orchestrators."""
    return {"status": "ok"}


# ──────────────────────────────────────
# Plant Catalog API
# ──────────────────────────────────────

@app.get("/api/plants")
def api_get_plants(search: Optional[str] = None):
    """
    Get list of all herbal plants.
    Supports optional case-insensitive search by name, latin_name, class_id, or benefits.
    """
    plants = get_all_plants()
    if search:
        q = search.lower().strip()

        def match_plant(p):
            if (
                q in p.get("name", "").lower()
                or q in p.get("latin_name", "").lower()
                or q in p.get("class_id", "").lower()
                or any(q in str(t).lower() for t in p.get("tag", []))
            ):
                return True

            for b in p.get("benefit", []):
                if isinstance(b, dict):
                    if q in b.get("name", "").lower() or q in b.get("description", "").lower():
                        return True
                elif isinstance(b, str) and q in b.lower():
                    return True

            for b in p.get("benefits", []):
                if isinstance(b, str) and q in b.lower():
                    return True

            return False

        plants = [p for p in plants if match_plant(p)]
    return JSONResponse({"total": len(plants), "data": plants})


@app.get("/api/plants/{class_id}")
def api_get_plant_detail(class_id: str):
    """
    Get detailed information for a single herbal plant by its class_id.
    """
    clean_id = class_id.strip().lower().replace(" ", "_")
    plant = get_plant_by_id(clean_id)
    if not plant:
        return JSONResponse(
            {"error": f"Tanaman dengan ID '{class_id}' tidak ditemukan."},
            status_code=404,
        )
    return JSONResponse(plant)


# ──────────────────────────────────────
# Classification API
# ──────────────────────────────────────

@app.post("/api/classify")
def api_classify(
    request: Request,
    image: Optional[UploadFile] = File(None),
    user_id: Optional[str] = Form(None),
    x_user_id: Optional[str] = Header(None),
):
    """
    Accepts an image upload, runs the classifier, and returns JSON.
    Sync endpoint (def) so FastAPI runs it in a threadpool — inference is CPU-bound.
    """
    if image is None or not image.filename:
        return JSONResponse({"error": "Tidak ada file gambar yang diunggah."}, status_code=400)

    if not allowed_file(image.filename):
        return JSONResponse(
            {"error": "Format file tidak didukung. Gunakan JPG, PNG, atau WebP."},
            status_code=400,
        )

    ext = image.filename.rsplit(".", 1)[1].lower()
    unique_filename = f"{uuid.uuid4().hex}.{ext}"
    filepath = os.path.join(UPLOAD_FOLDER, unique_filename)

    image.file.seek(0)
    with open(filepath, "wb") as buffer:
        shutil.copyfileobj(image.file, buffer)

    result = predict_leaf(filepath)
    result["image_url"] = build_image_url(request, unique_filename)

    resolved_user_id = user_id or x_user_id
    scan_id = save_scan_history(resolved_user_id, result)
    if scan_id:
        result["scan_id"] = scan_id

    return JSONResponse(result)


@app.get("/uploads/{filename}")
def uploaded_file(filename: str):
    """Serve uploaded files."""
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    if not os.path.isfile(filepath):
        return JSONResponse({"error": "File tidak ditemukan."}, status_code=404)
    return FileResponse(filepath)


# ──────────────────────────────────────
# Upload Size Limit (replaces Flask MAX_CONTENT_LENGTH)
# ──────────────────────────────────────

@app.middleware("http")
async def limit_upload_size(request: Request, call_next):
    if request.method in ("POST", "PUT", "PATCH"):
        content_length = request.headers.get("content-length")
        if content_length and int(content_length) > MAX_CONTENT_LENGTH:
            return JSONResponse(
                {"error": "Ukuran file terlalu besar. Maksimal 16 MB."},
                status_code=413,
            )
    return await call_next(request)


# ──────────────────────────────────────
# Error Handlers (JSON only)
# ──────────────────────────────────────

@app.exception_handler(404)
async def page_not_found(request: Request, exc):
    return JSONResponse({"error": "Endpoint tidak ditemukan."}, status_code=404)


@app.exception_handler(500)
async def internal_error(request: Request, exc):
    return JSONResponse({"error": "Terjadi kesalahan server."}, status_code=500)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
