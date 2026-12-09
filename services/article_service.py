"""Article storage service.

Menyimpan artikel di Firestore collection ``articles`` bila Firebase
tersedia. Tanpa kredensial Firebase, data disimpan di ``data/articles.json``
sehingga development tetap jalan sepenuhnya offline.
"""

import json
import logging
import os
import threading
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from services.firestore_service import init_firebase

logger = logging.getLogger("article_service")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "articles.json")

_lock = threading.Lock()

ARTICLE_FIELDS = (
    "title",
    "description",
    "category",
    "author_name",
    "author_initials",
    "image_url",
    "content",
    "source_url",
    "source_name",
    "is_featured",
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def time_ago(created_at: Optional[str]) -> str:
    """Ubah timestamp ISO menjadi label relatif berbahasa Indonesia."""
    if not created_at:
        return ""
    try:
        created = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        delta = _now() - created
    except (ValueError, TypeError):
        return ""

    seconds = max(int(delta.total_seconds()), 0)
    if seconds < 60:
        return "Baru saja"
    minutes = seconds // 60
    if minutes < 60:
        return f"{minutes} Menit Lalu"
    hours = minutes // 60
    if hours < 24:
        return f"{hours} Jam Lalu"
    days = hours // 24
    if days < 7:
        return f"{days} Hari Lalu"
    if days < 30:
        return f"{days // 7} Minggu Lalu"
    return created.strftime("%d %b %Y")


def _serialize(item: Dict[str, Any]) -> Dict[str, Any]:
    data = dict(item)
    data["time_ago"] = time_ago(data.get("created_at"))
    return data


def _default_articles() -> List[Dict[str, Any]]:
    """Seed artikel awal (mengikuti konten yang sebelumnya hardcoded di Flutter)."""
    now = _now()

    def article(
        article_id: str,
        title: str,
        category: str,
        author_name: str,
        author_initials: str,
        image_url: str,
        content: str,
        minutes_ago: int,
        is_featured: bool = False,
    ) -> Dict[str, Any]:
        return {
            "id": article_id,
            "title": title,
            "description": content.split("\n\n")[0][:220],
            "category": category,
            "author_name": author_name,
            "author_initials": author_initials,
            "image_url": image_url,
            "content": content,
            "is_featured": is_featured,
            "created_at": _iso(now - timedelta(minutes=minutes_ago)),
            "updated_at": _iso(now - timedelta(minutes=minutes_ago)),
        }

    return [
        article(
            "featured_1",
            "Potensi Senyawa Flavonoid Pegagan dalam Regenerasi Sel Otak dan Penuaan Dini",
            "Fakta Ilmiah",
            "dr. Burhanuddin Ihsan S.Pk, M.Si.",
            "BI",
            "https://images.unsplash.com/photo-1518531933037-91b2f5f229cc?w=800&auto=format&fit=crop&q=80",
            "Tanaman pegagan (Centella asiatica) telah lama dikenal dalam pengobatan tradisional Nusantara dan Ayurveda. "
            "Kajian preklinis terbaru membuktikan bahwa ekstrak terstandar yang kaya akan senyawa asiatikosida dan madekasosida "
            "memicu neurogenesis pada hippocampus otak.\n\n"
            "Senyawa flavonoid aktif pada pegagan berperan sebagai antioksidan kuat yang melindungi membran sel neuron dari stres "
            "oksidatif dan penumpukan plak amiloid-beta. Hal ini memperlambat proses penuaan dini sel otak dan membantu meningkatkan "
            "konsentrasi secara signifikan.\n\n"
            "Catatan Dokter: Penggunaan herbal pegagan sebaiknya dikonsumsi dengan dosis terukur (300-500 mg ekstrak kering per hari) "
            "dan diseduh dengan air bersuhu 70-80 derajat Celsius agar kandungan bioaktif tidak rusak.",
            8,
            is_featured=True,
        ),
        article(
            "art_1",
            "Waspadai Gejala Awal Serangan Jantung Sedini Mungkin",
            "Tips Dokter",
            "dr. Daana Hafidhil Islam S.Pk, M.Si.",
            "DH",
            "https://images.unsplash.com/photo-1584515979956-d9f6e5d09982?w=800&auto=format&fit=crop&q=80",
            "Penyakit jantung sering kali tidak menunjukkan gejala yang jelas pada tahap awal. Mengenali tanda-tandanya sejak dini "
            "sangat penting untuk mencegah komplikasi yang lebih serius.\n\n"
            "Beberapa gejala awal yang perlu diwaspadai antara lain nyeri dada, sesak napas saat aktivitas ringan, mudah lelah, "
            "serta rasa tidak nyaman yang menjalar ke lengan, leher, atau rahang.\n\n"
            "Tips Dokter: Terapkan pola makan sehat, rutin berolahraga, kelola stres, dan lakukan pemeriksaan kesehatan berkala, "
            "terutama bila memiliki riwayat hipertensi atau kolesterol tinggi.",
            8,
        ),
        article(
            "art_2",
            "UNS Solo Jadi Pusat Pengembangan Obat Herbal",
            "Uji Klinis",
            "Prof. Dr. dr. Hartono, M.Si.",
            "HO",
            "https://images.unsplash.com/photo-1576091160399-112ba8d25d1d?w=800&auto=format&fit=crop&q=80",
            "Universitas Sebelas Maret (UNS) Surakarta secara resmi diresmikan sebagai pusat riset dan hilirisasi fitofarmaka "
            "unggulan di Indonesia. Fasilitas ini menggabungkan uji in vitro, uji in vivo, hingga tahap uji klinis fase III.\n\n"
            "Riset difokuskan pada standarisasi ekstrak rimpang herbal asli nusantara seperti Curcuma xanthorrhiza (temulawak) "
            "dan Zingiber officinale (jahe merah) guna menghasilkan fitofarmaka berdaya saing global.",
            3 * 24 * 60,
        ),
        article(
            "art_3",
            "Standarisasi Ekstrak Herbal untuk Terapi Modern",
            "Uji Klinis",
            "Prof. Dr. dr. Hartono, M.Si.",
            "HO",
            "https://images.unsplash.com/photo-1582719478250-c89cae4dc85b?w=800&auto=format&fit=crop&q=80",
            "Pengembangan obat herbal terstandar membutuhkan sinergi multi-disiplin antara farmakologi, bioteknologi, dan dunia "
            "klinis modern. Melalui standarisasi senyawa bioaktif, herbal Indonesia siap menjadi alternatif terapi primer.\n\n"
            "Setiap batch ekstrak diuji kadar senyawa aktifnya, bebas kontaminan, dan memiliki efek farmakologis yang konsisten "
            "sebelum masuk ke tahap uji klinis.",
            3 * 24 * 60,
        ),
    ]


def _load_local() -> List[Dict[str, Any]]:
    if not os.path.exists(DATA_PATH):
        items = _default_articles()
        _write_local(items)
        return items
    try:
        with open(DATA_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
    except (OSError, json.JSONDecodeError) as e:
        logger.error(f"[Articles] Gagal membaca {DATA_PATH}: {e}")
    return []


def _write_local(items: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    tmp_path = f"{DATA_PATH}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp_path, DATA_PATH)


def _firestore_client():
    return init_firebase()


def _filter_articles(
    items: List[Dict[str, Any]],
    search: Optional[str] = None,
    category: Optional[str] = None,
    featured: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    result = list(items)
    if featured is not None:
        result = [a for a in result if bool(a.get("is_featured")) == featured]
    if category:
        wanted = category.strip().lower()
        result = [a for a in result if str(a.get("category", "")).lower() == wanted]
    if search:
        q = search.strip().lower()
        result = [
            a
            for a in result
            if q in str(a.get("title", "")).lower()
            or q in str(a.get("description", "")).lower()
            or q in str(a.get("content", "")).lower()
            or q in str(a.get("category", "")).lower()
            or q in str(a.get("author_name", "")).lower()
        ]
    result.sort(key=lambda a: str(a.get("created_at", "")), reverse=True)
    return result


def list_articles(
    search: Optional[str] = None,
    category: Optional[str] = None,
    featured: Optional[bool] = None,
    limit: int = 50,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    client = _firestore_client()
    items: Optional[List[Dict[str, Any]]] = None

    if client is not None:
        try:
            docs = client.collection("articles").stream()
            remote = []
            for doc in docs:
                data = doc.to_dict() or {}
                data.setdefault("id", doc.id)
                remote.append(data)
            if remote:
                items = remote
        except Exception as e:
            logger.error(f"[Articles] Gagal membaca Firestore: {e}")

    if items is None:
        with _lock:
            items = _load_local()

    filtered = _filter_articles(items, search=search, category=category, featured=featured)
    page = filtered[offset : offset + limit]
    return [_serialize(a) for a in page]


def get_article(article_id: str) -> Optional[Dict[str, Any]]:
    client = _firestore_client()
    if client is not None:
        try:
            doc = client.collection("articles").document(article_id).get()
            if doc.exists:
                data = doc.to_dict() or {}
                data.setdefault("id", doc.id)
                return _serialize(data)
        except Exception as e:
            logger.error(f"[Articles] Gagal mengambil artikel {article_id}: {e}")

    with _lock:
        for item in _load_local():
            if item.get("id") == article_id:
                return _serialize(item)
    return None


def create_article(payload: Dict[str, Any]) -> Dict[str, Any]:
    now = _iso(_now())
    item = {
        "id": payload.get("id") or uuid.uuid4().hex,
        "title": str(payload.get("title", "")).strip(),
        "description": str(payload.get("description", "")).strip(),
        "category": str(payload.get("category") or "Umum").strip(),
        "author_name": str(payload.get("author_name") or "Admin HerbalScan").strip(),
        "author_initials": str(payload.get("author_initials") or "AH").strip()[:4],
        "image_url": str(payload.get("image_url") or "").strip(),
        "content": str(payload.get("content") or "").strip(),
        "source_url": str(payload.get("source_url") or "").strip(),
        "source_name": str(payload.get("source_name") or "").strip(),
        "is_featured": bool(payload.get("is_featured", False)),
        "created_at": now,
        "updated_at": now,
    }

    client = _firestore_client()
    if client is not None:
        try:
            client.collection("articles").document(item["id"]).set(item)
            return _serialize(item)
        except Exception as e:
            logger.error(f"[Articles] Gagal menyimpan artikel ke Firestore: {e}")

    with _lock:
        items = _load_local()
        items.append(item)
        _write_local(items)
    return _serialize(item)


def update_article(article_id: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    updates = {k: payload[k] for k in ARTICLE_FIELDS if k in payload}
    if not updates:
        return get_article(article_id)
    updates["updated_at"] = _iso(_now())

    client = _firestore_client()
    if client is not None:
        try:
            doc_ref = client.collection("articles").document(article_id)
            if not doc_ref.get().exists:
                return None
            doc_ref.update(updates)
            data = doc_ref.get().to_dict() or {}
            data.setdefault("id", article_id)
            return _serialize(data)
        except Exception as e:
            logger.error(f"[Articles] Gagal memperbarui artikel di Firestore: {e}")

    with _lock:
        items = _load_local()
        for item in items:
            if item.get("id") == article_id:
                item.update(updates)
                _write_local(items)
                return _serialize(item)
    return None


def delete_article(article_id: str) -> bool:
    client = _firestore_client()
    if client is not None:
        try:
            doc_ref = client.collection("articles").document(article_id)
            if not doc_ref.get().exists:
                return False
            doc_ref.delete()
            return True
        except Exception as e:
            logger.error(f"[Articles] Gagal menghapus artikel di Firestore: {e}")

    with _lock:
        items = _load_local()
        remaining = [a for a in items if a.get("id") != article_id]
        if len(remaining) == len(items):
            return False
        _write_local(remaining)
    return True


def count_articles() -> int:
    return len(list_articles(limit=100000))


__all__ = [
    "list_articles",
    "get_article",
    "create_article",
    "update_article",
    "delete_article",
    "count_articles",
    "time_ago",
]
