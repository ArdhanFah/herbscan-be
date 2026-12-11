import logging
import os
import uuid
from typing import Optional

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from config import Config
from services import scan_service
from services.image_utils import (
    allowed_file,
    detect_image_type,
    validate_image_bytes,
)
from services.ml_service import predict_leaf
from services.firestore_service import (
    get_all_plants,
    get_plant_by_id,
)
from routers.articles import router as articles_router
from routers.articles import admin_router as articles_admin_router
from routers.scans import router as scans_router
from routers.dashboard import router as dashboard_router
from routers.admin_plants import router as admin_plants_router

logger = logging.getLogger("herbalscan")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_FOLDER = os.path.join(BASE_DIR, "static")
UPLOAD_FOLDER = Config.UPLOAD_FOLDER
PLANT_IMAGES_FOLDER = Config.PLANT_IMAGES_FOLDER
MAX_CONTENT_LENGTH = Config.MAX_CONTENT_LENGTH
ALLOWED_EXTENSIONS = Config.ALLOWED_EXTENSIONS

os.makedirs(STATIC_FOLDER, exist_ok=True)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PLANT_IMAGES_FOLDER, exist_ok=True)

app = FastAPI(title="HerbalScan API", version="2.0.0")
app.mount("/static", StaticFiles(directory=STATIC_FOLDER), name="static")

# ──────────────────────────────────────
# Rate Limiter (slowapi)
# ──────────────────────────────────────

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter


@app.exception_handler(RateLimitExceeded)
async def rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(
        {"error": "Terlalu banyak permintaan. Silakan coba lagi nanti."},
        status_code=429,
    )


# ──────────────────────────────────────
# CORS (Flutter Web / production domains)
# ──────────────────────────────────────

if Config.APP_ENV == "production" and (not Config.CORS_ORIGINS or "*" in Config.CORS_ORIGINS):
    logger.warning(
        "[CORS] APP_ENV=production tetapi CORS_ORIGINS kosong atau memakai '*'. "
        "Atur environment variable CORS_ORIGINS dengan domain produksi yang diizinkan."
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=Config.CORS_ORIGINS,
    allow_credentials="*" not in Config.CORS_ORIGINS and len(Config.CORS_ORIGINS) > 0,
    allow_methods=["*"],
    allow_headers=["*"],
)


def build_image_url(request: Request, filename: str) -> str:
    """Absolute URL for an uploaded file (respects PUBLIC_BASE_URL if set)."""
    if Config.PUBLIC_BASE_URL:
        return f"{Config.PUBLIC_BASE_URL.rstrip('/')}/uploads/{filename}"
    return str(request.url_for("uploaded_file", filename=filename))


def build_plant_image_url(request: Request, image_value: Optional[str]) -> str:
    """Absolute public URL for a static plant catalog image (respects PUBLIC_BASE_URL if set)."""
    if not image_value:
        return ""
    if image_value.startswith(("http://", "https://")):
        return image_value
    filename = os.path.basename(image_value)
    if Config.PUBLIC_BASE_URL:
        return f"{Config.PUBLIC_BASE_URL.rstrip('/')}/static/plants/{filename}"
    return str(request.url_for("plant_image_file", filename=filename))


def attach_plant_image_url(request: Request, plant: dict) -> dict:
    """Return a copy of plant metadata enriched with a public image_url."""
    item = dict(plant)
    item["image_url"] = build_plant_image_url(request, item.get("image"))
    return item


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
            "popular_plants": "GET /api/plants/popular",
            "plant_detail": "GET /api/plants/{class_id}",
            "plant_image": "GET /static/plants/{filename}",
            "classify": "POST /api/classify",
            "uploaded_file": "GET /uploads/{filename}",
            "articles": "GET /api/articles",
            "article_detail": "GET /api/articles/{article_id}",
            "scans": "GET /api/scans",
            "dashboard": "GET /api/dashboard",
            "dashboard_summary": "GET /api/dashboard/summary",
            "admin_articles": "POST/PUT/DELETE /api/admin/articles",
            "admin_plants": "POST/PUT/DELETE /api/admin/plants",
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
def api_get_plants(request: Request, search: Optional[str] = None):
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
    enriched_plants = [attach_plant_image_url(request, p) for p in plants]
    return JSONResponse({"total": len(enriched_plants), "data": enriched_plants})


@app.get("/api/plants/popular")
def api_popular_plants(request: Request, limit: int = 5):
    """
    Tanaman paling sering dipindai (dari riwayat scan), dilengkapi data katalog.
    Bila riwayat masih kosong, daftar diisi dari katalog agar dashboard tetap tampil.
    """
    limit = max(1, min(limit, 20))
    plants = get_all_plants()
    by_id = {p.get("class_id"): p for p in plants if p.get("class_id")}

    data = []
    used = set()
    for entry in scan_service.popular_plants(limit=limit):
        plant = by_id.get(entry.get("class_id"))
        if plant is None:
            continue
        item = attach_plant_image_url(request, plant)
        item["scan_count"] = entry.get("count", 0)
        data.append(item)
        used.add(entry.get("class_id"))

    for plant in plants:
        if len(data) >= limit:
            break
        class_id = plant.get("class_id")
        if class_id in used or not plant.get("is_herbal", True):
            continue
        item = attach_plant_image_url(request, plant)
        item["scan_count"] = 0
        data.append(item)
        used.add(class_id)

    return {"total": len(data), "data": data}


@app.get("/api/plants/{class_id}")
def api_get_plant_detail(request: Request, class_id: str):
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
    return JSONResponse(attach_plant_image_url(request, plant))


# ──────────────────────────────────────
# Classification API
# ──────────────────────────────────────

@app.post("/api/classify")
@limiter.limit(Config.RATE_LIMIT_CLASSIFY)
def api_classify(
    request: Request,
    image: Optional[UploadFile] = File(None),
    device_id: Optional[str] = Form(None),
):
    """
    Accepts an image upload, validates magic bytes & integrity, runs the classifier,
    and returns JSON.
    Sync endpoint (def) so FastAPI runs it in a threadpool — inference is CPU-bound.
    """
    if image is None:
        return JSONResponse({"error": "Tidak ada file gambar yang diunggah."}, status_code=400)

    image.file.seek(0)
    content = image.file.read()
    if not content:
        return JSONResponse({"error": "File gambar kosong."}, status_code=400)

    if len(content) > MAX_CONTENT_LENGTH:
        return JSONResponse(
            {"error": "Ukuran file terlalu besar. Maksimal 16 MB."},
            status_code=413,
        )

    validation_error = validate_image_bytes(content)
    if validation_error:
        return JSONResponse({"error": validation_error}, status_code=400)

    # Sebagian klien (mis. image_picker iOS) bisa mengirim filename kosong.
    # Validasi tetap memakai isi file, lalu tentukan ekstensi dari magic bytes.
    filename = (image.filename or "").strip()
    if filename and not allowed_file(filename):
        return JSONResponse(
            {"error": "Format file tidak didukung. Gunakan JPG, PNG, atau WebP."},
            status_code=400,
        )

    ext = detect_image_type(content) or "jpg"
    unique_filename = f"{uuid.uuid4().hex}.{ext}"
    filepath = os.path.join(UPLOAD_FOLDER, unique_filename)

    with open(filepath, "wb") as buffer:
        buffer.write(content)

    result = predict_leaf(filepath)
    result["image_url"] = build_image_url(request, unique_filename)

    scan = scan_service.record_scan(result, device_id=device_id)
    if scan:
        result["scan_id"] = scan["id"]

    return JSONResponse(result)


@app.get("/static/plants/{filename}")
def plant_image_file(filename: str):
    """Serve public static catalog plant images."""
    safe_name = os.path.basename(filename)
    filepath = os.path.join(PLANT_IMAGES_FOLDER, safe_name)
    if not os.path.isfile(filepath):
        return JSONResponse({"error": "Gambar tanaman tidak ditemukan."}, status_code=404)
    return FileResponse(filepath)


@app.get("/uploads/{filename}")
def uploaded_file(filename: str):
    """Serve uploaded files."""
    safe_name = os.path.basename(filename)
    filepath = os.path.join(UPLOAD_FOLDER, safe_name)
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


# ──────────────────────────────────────
# Additional routers (articles, scans, dashboard, admin)
# ──────────────────────────────────────

app.include_router(articles_router)
app.include_router(articles_admin_router)
app.include_router(scans_router)
app.include_router(dashboard_router)
app.include_router(admin_plants_router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
