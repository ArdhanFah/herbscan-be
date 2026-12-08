"""CRUD admin untuk katalog tanaman + upload gambar."""

import os
import re
import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from config import Config
from services import firestore_service
from services.auth import require_admin
from services.image_utils import allowed_file, validate_image_bytes

router = APIRouter(
    prefix="/api/admin/plants",
    tags=["admin: plants"],
    dependencies=[Depends(require_admin)],
)

SLUG_RE = re.compile(r"^[a-z0-9_]+$")


def _normalize_class_id(value: str) -> str:
    slug = re.sub(r"[\s\-]+", "_", value.strip().lower())
    slug = re.sub(r"[^a-z0-9_]", "", slug)
    return slug


class PlantCreate(BaseModel):
    class_id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=120)
    latin_name: str = ""
    kategori_id: str = "daun_herbal"
    family: str = ""
    description: str = ""
    tag: List[str] = Field(default_factory=list)
    benefit: List[Dict[str, Any]] = Field(default_factory=list)
    recommendation: Optional[Dict[str, Any]] = None
    youtube: str = ""
    image: Optional[str] = None
    is_herbal: bool = True


class PlantUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    latin_name: Optional[str] = None
    kategori_id: Optional[str] = None
    family: Optional[str] = None
    description: Optional[str] = None
    tag: Optional[List[str]] = None
    benefit: Optional[List[Dict[str, Any]]] = None
    recommendation: Optional[Dict[str, Any]] = None
    youtube: Optional[str] = None
    image: Optional[str] = None
    is_herbal: Optional[bool] = None


def _with_image_url(request: Request, plant: Dict[str, Any]) -> Dict[str, Any]:
    item = dict(plant)
    image = item.get("image")
    if image and not str(image).startswith(("http://", "https://")):
        filename = os.path.basename(str(image))
        item["image_url"] = str(request.url_for("plant_image_file", filename=filename))
    else:
        item["image_url"] = image or ""
    return item


@router.post("", status_code=201)
def api_admin_create_plant(request: Request, payload: PlantCreate):
    class_id = _normalize_class_id(payload.class_id)
    if not class_id or not SLUG_RE.match(class_id):
        raise HTTPException(status_code=400, detail="class_id tidak valid.")

    created = firestore_service.create_plant(class_id, payload.model_dump(exclude={"class_id"}))
    if created is None:
        raise HTTPException(status_code=409, detail=f"Tanaman '{class_id}' sudah ada.")
    return _with_image_url(request, created)


@router.put("/{class_id}")
def api_admin_update_plant(request: Request, class_id: str, payload: PlantUpdate):
    updates = payload.model_dump(exclude_unset=True)
    updated = firestore_service.update_plant(class_id, updates)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Tanaman '{class_id}' tidak ditemukan.")
    return _with_image_url(request, updated)


@router.delete("/{class_id}")
def api_admin_delete_plant(class_id: str):
    if not firestore_service.delete_plant(class_id):
        raise HTTPException(status_code=404, detail=f"Tanaman '{class_id}' tidak ditemukan.")
    return {"deleted": True, "class_id": class_id}


@router.post("/{class_id}/image")
async def api_admin_upload_plant_image(
    request: Request,
    class_id: str,
    image: UploadFile = File(...),
):
    plant = firestore_service.get_plant_by_id(class_id)
    if plant is None:
        raise HTTPException(status_code=404, detail=f"Tanaman '{class_id}' tidak ditemukan.")

    if not image.filename or not allowed_file(image.filename):
        raise HTTPException(
            status_code=400,
            detail="Format file tidak didukung. Gunakan JPG, PNG, atau WebP.",
        )

    content = await image.read()
    if not content:
        raise HTTPException(status_code=400, detail="File gambar kosong.")
    if len(content) > Config.MAX_CONTENT_LENGTH:
        raise HTTPException(status_code=413, detail="Ukuran file terlalu besar. Maksimal 16 MB.")

    error = validate_image_bytes(content)
    if error:
        raise HTTPException(status_code=400, detail=error)

    ext = image.filename.rsplit(".", 1)[1].lower()
    filename = f"{class_id}_{uuid.uuid4().hex[:8]}.{ext}"
    dest = os.path.join(Config.PLANT_IMAGES_FOLDER, filename)
    os.makedirs(Config.PLANT_IMAGES_FOLDER, exist_ok=True)
    with open(dest, "wb") as f:
        f.write(content)

    old_image = plant.get("image")
    updated = firestore_service.update_plant(class_id, {"image": filename})

    # Hapus file lama bila masih berada di folder katalog.
    if old_image and not str(old_image).startswith(("http://", "https://")):
        old_name = os.path.basename(str(old_image))
        old_path = os.path.join(Config.PLANT_IMAGES_FOLDER, old_name)
        if old_name != filename and os.path.isfile(old_path):
            try:
                os.remove(old_path)
            except OSError:
                pass

    return _with_image_url(request, updated or {**plant, "image": filename})
