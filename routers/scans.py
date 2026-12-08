"""Endpoint riwayat pindai (scan history)."""

from typing import Optional

from fastapi import APIRouter, Header, HTTPException, Query

from services import scan_service
from services.auth import is_admin_key

router = APIRouter(prefix="/api/scans", tags=["scans"])


@router.get("")
def api_list_scans(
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
    return {"total": len(items), "data": items}


@router.get("/{scan_id}")
def api_get_scan(scan_id: str):
    item = scan_service.get_scan(scan_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Riwayat scan '{scan_id}' tidak ditemukan.")
    return item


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
