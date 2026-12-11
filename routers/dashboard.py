"""Endpoint agregat untuk dashboard pengguna maupun admin.

Selain ringkasan statistik, endpoint ``GET /api/dashboard`` menggabungkan data
yang dipakai beranda Flutter: riwayat pindai terbaru, tanaman populer, dan
artikel pilihan. Tujuannya agar aplikasi cukup melakukan satu request untuk
merender beranda, lalu tetap memakai data lokal sebagai fallback offline.
"""

import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Query, Request

from config import Config
from routers.scans import _catalog_index, _enrich_scan
from services import article_service, scan_service
from services.firestore_service import get_all_plants

router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])


def _absolute_plant_image(request: Request, plant: Dict[str, Any]) -> Dict[str, Any]:
    """Salin data tanaman lalu lengkapi dengan URL gambar absolut."""
    item = dict(plant)
    image = str(item.get("image") or "").strip()
    if not image:
        item["image_url"] = ""
        return item
    if image.startswith(("http://", "https://")):
        item["image_url"] = image
        return item

    filename = os.path.basename(image)
    if Config.PUBLIC_BASE_URL:
        item["image_url"] = (
            f"{Config.PUBLIC_BASE_URL.rstrip('/')}/static/plants/{filename}"
        )
    else:
        item["image_url"] = str(
            request.url_for("plant_image_file", filename=filename)
        )
    return item


def _absolute_article_image(
    request: Request, article: Dict[str, Any]
) -> Dict[str, Any]:
    """Ubah path gambar statis artikel menjadi URL absolut."""
    item = dict(article)
    image = str(item.get("image_url") or "").strip()
    if image and not image.startswith(("http://", "https://")):
        filename = os.path.basename(image)
        if Config.PUBLIC_BASE_URL:
            base = Config.PUBLIC_BASE_URL.rstrip("/")
        else:
            base = str(request.base_url).rstrip("/")
        item["image_url"] = f"{base}/static/articles/{filename}"
    return item


def _popular_plants(
    request: Request, plants: List[Dict[str, Any]], limit: int
) -> List[Dict[str, Any]]:
    """Tanaman populer dari riwayat, dilengkapi katalog bila riwayat kosong."""
    by_id = {p.get("class_id"): p for p in plants if p.get("class_id")}
    data: List[Dict[str, Any]] = []
    used = set()

    for entry in scan_service.popular_plants(limit=limit):
        class_id = entry.get("class_id")
        plant = by_id.get(class_id)
        if plant is None:
            continue
        item = _absolute_plant_image(request, plant)
        item["scan_count"] = entry.get("count", 0)
        data.append(item)
        used.add(class_id)

    # Isi sisa slot dengan katalog agar beranda tidak kosong saat belum ada scan.
    for plant in plants:
        if len(data) >= limit:
            break
        class_id = plant.get("class_id")
        if class_id in used or not plant.get("is_herbal", True):
            continue
        item = _absolute_plant_image(request, plant)
        item["scan_count"] = 0
        data.append(item)
        used.add(class_id)

    return data


def _featured_articles(
    request: Request, limit: int
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Ambil artikel unggulan lalu lengkapi dengan artikel terbaru."""
    featured = article_service.list_articles(featured=True, limit=limit)

    if len(featured) < limit:
        used_ids = {a.get("id") for a in featured}
        for article in article_service.list_articles(limit=limit * 3):
            if len(featured) >= limit:
                break
            if article.get("id") in used_ids:
                continue
            featured.append(article)
            used_ids.add(article.get("id"))

    latest = article_service.list_articles(limit=limit)

    return (
        [_absolute_article_image(request, a) for a in featured],
        [_absolute_article_image(request, a) for a in latest],
    )


def _dashboard_payload(
    request: Request,
    device_id: Optional[str],
    recent_limit: int,
    popular_limit: int,
    article_limit: int,
) -> Dict[str, Any]:
    plants = get_all_plants()
    stats = scan_service.scan_stats(device_id=device_id)
    catalog = _catalog_index()

    recent = scan_service.list_scans(device_id=device_id, limit=recent_limit)
    recent_scans = [_enrich_scan(item, catalog, request) for item in recent]

    featured_articles, latest_articles = _featured_articles(request, article_limit)

    return {
        "generated_at": datetime.now(timezone.utc)
        .isoformat()
        .replace("+00:00", "Z"),
        "device_id": device_id,
        "summary": {
            "plants_total": len(plants),
            "herbal_plants_total": sum(
                1 for p in plants if p.get("is_herbal", True)
            ),
            "articles_total": article_service.count_articles(),
            "total_scans": stats["total_scans"],
            "scans_today": stats["scans_today"],
            "scans_week": stats["scans_week"],
            "scans_herbal": stats["scans_herbal"],
            "unique_plants_scanned": stats["unique_plants_scanned"],
            "top_plants": stats["top_plants"],
        },
        "recent_scans": recent_scans,
        "popular_plants": _popular_plants(request, plants, popular_limit),
        "featured_articles": featured_articles,
        "latest_articles": latest_articles,
    }


@router.get("")
def api_dashboard(
    request: Request,
    device_id: Optional[str] = Query(default=None, max_length=128),
    recent_limit: int = Query(default=5, ge=1, le=20),
    popular_limit: int = Query(default=6, ge=1, le=20),
    article_limit: int = Query(default=3, ge=1, le=20),
):
    """Data beranda lengkap dalam satu respons."""
    return _dashboard_payload(
        request=request,
        device_id=device_id,
        recent_limit=recent_limit,
        popular_limit=popular_limit,
        article_limit=article_limit,
    )


@router.get("/summary")
def api_dashboard_summary(
    device_id: Optional[str] = Query(default=None, max_length=128),
    recent_limit: int = Query(default=5, ge=1, le=20),
):
    """Ringkasan statistik (dipertahankan untuk klien lama)."""
    plants = get_all_plants()
    stats = scan_service.scan_stats(device_id=device_id)

    return {
        "plants_total": len(plants),
        "herbal_plants_total": sum(1 for p in plants if p.get("is_herbal", True)),
        "articles_total": article_service.count_articles(),
        "total_scans": stats["total_scans"],
        "scans_today": stats["scans_today"],
        "scans_week": stats["scans_week"],
        "scans_herbal": stats["scans_herbal"],
        "unique_plants_scanned": stats["unique_plants_scanned"],
        "top_plants": stats["top_plants"],
        "recent_scans": stats["recent_scans"][:recent_limit],
    }
