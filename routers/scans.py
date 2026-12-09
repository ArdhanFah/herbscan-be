"""Endpoint riwayat pindai (scan history)."""

import os
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Header, HTTPException, Query, Request

from config import Config
from services import scan_service
from services.auth import is_admin_key
from services.firestore_service import get_all_plants

router = APIRouter(prefix="/api/scans", tags=["scans"])


def _catalog_index() -> Dict[str, Dict[str, Any]]:
    return {
        plant["class_id"]: plant
        for plant in get_all_plants()
        if plant.get("class_id")
    }


def _enrich_scan(
    scan: Dict[str, Any],
    catalog: Dict[str, Dict[str, Any]],
    request: Request,
) -> Dict[str, Any]:
    """Lengkapi riwayat dengan data katalog yang dipakai beranda.

    Beranda menampilkan daftar khasiat pada modal detail riwayat. Riwayat hanya
    menyimpan hasil klasifikasi, jadi nama khasiat dan deskripsi diambil dari
    katalog saat dibaca. Dengan begitu data tetap lengkap setelah riwayat
    disinkronkan dari server (misalnya di perangkat atau browser lain).
    """
    item = dict(scan)
    plant = catalog.get(item.get("class_id"))
    if plant is None:
        item.setdefault("benefits", [])
        item.setdefault("description", None)
        return item

    benefits: List[str] = []
    for benefit in plant.get("benefit", []):
        if isinstance(benefit, dict):
            name = str(benefit.get("name") or "").strip()
        else:
            name = str(benefit).strip()
        if name:
            benefits.append(name)

    # Hasil klasifikasi terbaru sudah menyimpan khasiatnya sendiri; data katalog
    # hanya dipakai untuk riwayat lama yang belum punya field tersebut.
    if not item.get("benefits"):
        item["benefits"] = benefits
    item["description"] = item.get("description") or plant.get("description")

    # Riwayat lama bisa belum punya gambar; pakai foto katalog sebagai fallback.
    if not item.get("image_url") and plant.get("image"):
        filename = os.path.basename(str(plant["image"]))
        if Config.PUBLIC_BASE_URL:
            item["image_url"] = (
                f"{Config.PUBLIC_BASE_URL.rstrip('/')}/static/plants/{filename}"
            )
        else:
            item["image_url"] = str(
                request.url_for("plant_image_file", filename=filename)
            )

    return item


@router.get("")
def api_list_scans(
    request: Request,
    device_id: Optional[str] = Query(default=None, max_length=128),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    herbal_only: bool = Query(default=False),
):
    items = scan_service.list_scans(
        device_id=device_id,
        limit=limit,
        offset=offset,
        herbal_only=herbal_only,
    )
    catalog = _catalog_index()
    data = [_enrich_scan(item, catalog, request) for item in items]
    return {"total": len(data), "data": data}


@router.get("/{scan_id}")
def api_get_scan(request: Request, scan_id: str):
    item = scan_service.get_scan(scan_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Riwayat scan '{scan_id}' tidak ditemukan.")
    return _enrich_scan(item, _catalog_index(), request)


@router.delete("/{scan_id}")
def api_delete_scan(
    scan_id: str,
    device_id: Optional[str] = Query(default=None, max_length=128),
    x_admin_key: str = Header(default=""),
):
    item = scan_service.get_scan(scan_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Riwayat scan '{scan_id}' tidak ditemukan.")

    admin = is_admin_key(x_admin_key)
    if not admin and (not device_id or item.get("device_id") != device_id.strip()):
        raise HTTPException(
            status_code=403,
            detail="Sertakan device_id yang sesuai atau X-Admin-Key untuk menghapus riwayat.",
        )

    scan_service.delete_scan(scan_id)
    return {"deleted": True, "id": scan_id}


@router.delete("")
def api_clear_scans(
    device_id: Optional[str] = Query(default=None, max_length=128),
    x_admin_key: str = Header(default=""),
):
    admin = is_admin_key(x_admin_key)
    if not admin and not device_id:
        raise HTTPException(
            status_code=403,
            detail="Sertakan device_id atau X-Admin-Key untuk menghapus riwayat.",
        )
    removed = scan_service.clear_scans(None if admin and not device_id else device_id)
    return {"deleted": removed}
