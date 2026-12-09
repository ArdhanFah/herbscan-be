"""Endpoint artikel: baca publik + CRUD admin."""

import os
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from config import Config
from services import article_service
from services.auth import require_admin

router = APIRouter(prefix="/api/articles", tags=["articles"])
admin_router = APIRouter(
    prefix="/api/admin/articles",
    tags=["admin: articles"],
    dependencies=[Depends(require_admin)],
)


class ArticleCreate(BaseModel):
    id: Optional[str] = Field(default=None, max_length=64)
    title: str = Field(min_length=1, max_length=300)
    description: str = ""
    category: str = "Umum"
    author_name: str = "Admin HerbalScan"
    author_initials: str = "AH"
    image_url: str = ""
    content: str = ""
    source_url: str = ""
    source_name: str = ""
    is_featured: bool = False


class ArticleUpdate(BaseModel):
    title: Optional[str] = Field(default=None, min_length=1, max_length=300)
    description: Optional[str] = None
    category: Optional[str] = None
    author_name: Optional[str] = None
    author_initials: Optional[str] = None
    image_url: Optional[str] = None
    content: Optional[str] = None
    source_url: Optional[str] = None
    source_name: Optional[str] = None
    is_featured: Optional[bool] = None


def _with_absolute_image(request: Request, article: dict) -> dict:
    """Ubah path gambar statis artikel menjadi URL absolut sesuai host request."""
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


@router.get("")
def api_list_articles(
    request: Request,
    search: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    featured: Optional[bool] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    items = article_service.list_articles(
        search=search,
        category=category,
        featured=featured,
        limit=limit,
        offset=offset,
    )
    return {
        "total": len(items),
        "data": [_with_absolute_image(request, a) for a in items],
    }


@router.get("/{article_id}")
def api_get_article(article_id: str, request: Request):
    article = article_service.get_article(article_id)
    if article is None:
        raise HTTPException(status_code=404, detail=f"Artikel '{article_id}' tidak ditemukan.")
    return _with_absolute_image(request, article)


@admin_router.post("", status_code=201)
def api_create_article(payload: ArticleCreate):
    return article_service.create_article(payload.model_dump())


@admin_router.put("/{article_id}")
def api_update_article(article_id: str, payload: ArticleUpdate):
    updates = payload.model_dump(exclude_unset=True)
    article = article_service.update_article(article_id, updates)
    if article is None:
        raise HTTPException(status_code=404, detail=f"Artikel '{article_id}' tidak ditemukan.")
    return article


@admin_router.delete("/{article_id}")
def api_delete_article(article_id: str):
    if not article_service.delete_article(article_id):
        raise HTTPException(status_code=404, detail=f"Artikel '{article_id}' tidak ditemukan.")
    return {"deleted": True, "id": article_id}
