"""Scan history & analytics service.

Riwayat pindai disimpan di Firestore collection ``scans`` bila tersedia,
atau di ``data/scans.json`` untuk development offline.
"""

import json
import logging
import os
import threading
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from services.firestore_service import init_firebase

logger = logging.getLogger("scan_service")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "scans.json")

_lock = threading.Lock()

MAX_LOCAL_SCANS = 5000


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _load_local() -> List[Dict[str, Any]]:
    if not os.path.exists(DATA_PATH):
        return []
    try:
        with open(DATA_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
    except (OSError, json.JSONDecodeError) as e:
        logger.error(f"[Scans] Gagal membaca {DATA_PATH}: {e}")
    return []


def _write_local(items: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    tmp_path = f"{DATA_PATH}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(items[:MAX_LOCAL_SCANS], f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp_path, DATA_PATH)


def _sort_key(item: Dict[str, Any]) -> str:
    return str(item.get("created_at", ""))


def record_scan(result: Dict[str, Any], device_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Simpan satu hasil klasifikasi ke riwayat. Tidak pernah melempar error
    ke pemanggil agar kegagalan penyimpanan tidak menggagalkan klasifikasi."""
    try:
        created = _now()

        # Simpan khasiat & deskripsi agar modal detail riwayat di beranda tetap
        # lengkap, termasuk untuk hasil mock classifier yang tidak punya class_id.
        benefits: List[str] = []
        raw_benefits = result.get("benefits")
        if isinstance(raw_benefits, list):
            for benefit in raw_benefits:
                name = (
                    str(benefit.get("name") or "").strip()
                    if isinstance(benefit, dict)
                    else str(benefit).strip()
                )
                if name:
                    benefits.append(name)

        item = {
            "id": uuid.uuid4().hex,
            "device_id": (device_id or "").strip()[:128] or None,
            "class_id": result.get("class_id"),
            "plant_name": result.get("name"),
            "latin_name": result.get("latin_name"),
            "category": result.get("category"),
            "confidence": result.get("confidence"),
            "confidence_percent": result.get("confidence_percent"),
            "is_herbal": bool(result.get("is_herbal", False)),
            "is_real_model": bool(result.get("is_real_model", False)),
            "reject_reason": result.get("reject_reason"),
            "image_url": result.get("image_url"),
            "benefits": benefits,
            "description": result.get("description") or None,
            "created_at": _iso(created),
        }

        client = init_firebase()
        if client is not None:
            try:
                client.collection("scans").document(item["id"]).set(item)
                return item
            except Exception as e:
                logger.error(f"[Scans] Gagal menyimpan scan ke Firestore: {e}")

        with _lock:
            items = _load_local()
            items.insert(0, item)
            _write_local(items)
        return item
    except Exception as e:  # pragma: no cover - defensive
        logger.error(f"[Scans] Gagal mencatat scan: {e}")
        return None


def list_scans(
    device_id: Optional[str] = None,
    limit: int = 20,
    offset: int = 0,
    herbal_only: bool = False,
) -> List[Dict[str, Any]]:
    client = init_firebase()
    items: Optional[List[Dict[str, Any]]] = None

    if client is not None:
        try:
            docs = client.collection("scans").stream()
            remote = []
            for doc in docs:
                data = doc.to_dict() or {}
                data.setdefault("id", doc.id)
                remote.append(data)
            if remote:
                items = remote
        except Exception as e:
            logger.error(f"[Scans] Gagal membaca Firestore: {e}")

    if items is None:
        with _lock:
            items = _load_local()

    result = list(items)
    if device_id:
        wanted = device_id.strip()
        result = [s for s in result if s.get("device_id") == wanted]
    if herbal_only:
        result = [s for s in result if s.get("is_herbal")]

    result.sort(key=_sort_key, reverse=True)
    return result[offset : offset + limit]


def get_scan(scan_id: str) -> Optional[Dict[str, Any]]:
    client = init_firebase()
    if client is not None:
        try:
            doc = client.collection("scans").document(scan_id).get()
            if doc.exists:
                data = doc.to_dict() or {}
                data.setdefault("id", doc.id)
                return data
        except Exception as e:
            logger.error(f"[Scans] Gagal mengambil scan {scan_id}: {e}")

    with _lock:
        for item in _load_local():
            if item.get("id") == scan_id:
                return item
    return None


def delete_scan(scan_id: str, device_id: Optional[str] = None) -> bool:
    existing = get_scan(scan_id)
    if existing is None:
        return False
    if device_id and existing.get("device_id") != device_id.strip():
        return False

    client = init_firebase()
    if client is not None:
        try:
            client.collection("scans").document(scan_id).delete()
            return True
        except Exception as e:
            logger.error(f"[Scans] Gagal menghapus scan di Firestore: {e}")

    with _lock:
        items = _load_local()
        remaining = [s for s in items if s.get("id") != scan_id]
        if len(remaining) == len(items):
            return False
        _write_local(remaining)
    return True


def clear_scans(device_id: Optional[str] = None) -> int:
    """Hapus riwayat. Tanpa device_id, seluruh riwayat dihapus (admin)."""
    client = init_firebase()
    removed = 0

    if client is not None:
        try:
            for doc in client.collection("scans").stream():
                data = doc.to_dict() or {}
                if device_id and data.get("device_id") != device_id.strip():
                    continue
                doc.reference.delete()
                removed += 1
            return removed
        except Exception as e:
            logger.error(f"[Scans] Gagal menghapus riwayat di Firestore: {e}")

    with _lock:
        items = _load_local()
        if device_id:
            wanted = device_id.strip()
            remaining = [s for s in items if s.get("device_id") != wanted]
        else:
            remaining = []
        removed = len(items) - len(remaining)
        _write_local(remaining)
    return removed


def scan_stats(device_id: Optional[str] = None) -> Dict[str, Any]:
    """Agregat riwayat pindai untuk dashboard."""
    client = init_firebase()
    items: Optional[List[Dict[str, Any]]] = None

    if client is not None:
        try:
            docs = client.collection("scans").stream()
            remote = [dict(doc.to_dict() or {}, id=doc.id) for doc in docs]
            if remote:
                items = remote
        except Exception as e:
            logger.error(f"[Scans] Gagal membaca statistik dari Firestore: {e}")

    if items is None:
        with _lock:
            items = _load_local()

    if device_id:
        wanted = device_id.strip()
        items = [s for s in items if s.get("device_id") == wanted]

    today = _now().date()
    week_start = today - timedelta(days=6)

    def created_date(item: Dict[str, Any]) -> str:
        return str(item.get("created_at", ""))[:10]

    def is_today(item: Dict[str, Any]) -> bool:
        return created_date(item) == today.isoformat()

    def is_this_week(item: Dict[str, Any]) -> bool:
        created = created_date(item)
        return week_start.isoformat() <= created <= today.isoformat()

    counts: Dict[str, Dict[str, Any]] = {}
    for item in items:
        class_id = item.get("class_id")
        if not class_id:
            continue
        entry = counts.setdefault(
            class_id,
            {"class_id": class_id, "name": item.get("plant_name") or class_id, "count": 0},
        )
        entry["count"] += 1

    top_plants = sorted(counts.values(), key=lambda x: x["count"], reverse=True)[:5]
    sorted_items = sorted(items, key=_sort_key, reverse=True)

    return {
        "total_scans": len(items),
        "scans_today": sum(1 for item in items if is_today(item)),
        "scans_week": sum(1 for item in items if is_this_week(item)),
        "scans_herbal": sum(1 for item in items if item.get("is_herbal")),
        "unique_plants_scanned": len(
            {item.get("class_id") for item in items if item.get("class_id")}
        ),
        "top_plants": top_plants,
        "recent_scans": sorted_items[:5],
    }


def popular_plants(limit: int = 5) -> List[Dict[str, Any]]:
    """Tanaman paling sering dipindai (berdasarkan seluruh riwayat)."""
    return scan_stats().get("top_plants", [])[:limit]


__all__ = [
    "record_scan",
    "list_scans",
    "get_scan",
    "delete_scan",
    "clear_scans",
    "scan_stats",
    "popular_plants",
]
