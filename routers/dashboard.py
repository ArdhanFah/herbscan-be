"""Endpoint agregat untuk dashboard pengguna maupun admin."""

from typing import Optional

from fastapi import APIRouter, Query

from services import article_service, scan_service
from services.firestore_service import get_all_plants

router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])


@router.get("/summary")
def api_dashboard_summary(
    device_id: Optional[str] = Query(default=None, max_length=128),
    recent_limit: int = Query(default=5, ge=1, le=20),
):
    plants = get_all_plants()
    stats = scan_service.scan_stats(device_id=device_id)

    return {
        "plants_total": len(plants),
        "herbal_plants_total": sum(1 for p in plants if p.get("is_herbal", True)),
        "articles_total": article_service.count_articles(),
        "total_scans": stats["total_scans"],
        "scans_today": stats["scans_today"],
        "scans_herbal": stats["scans_herbal"],
        "top_plants": stats["top_plants"],
        "recent_scans": stats["recent_scans"][:recent_limit],
    }
